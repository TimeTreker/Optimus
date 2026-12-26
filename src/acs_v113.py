"""METIS V1.13. Causal, differentiable sensor readout. No map labels in forward()."""
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from acs_native import NativeACS, N, H, W, C, TTL, relative, rotxy, bilinear
from acs_v110 import cells, grid
from acs_v110_evidence import current_scan,aligned
from acs_v111 import Additions,relief,edge_hint
from acs_v111 import load_model
from acs_staged import read

START=Path('/v111/groups/group-004.pt')
SCALE=Path('/v111/web/amplitude.json')
RATES=dict(visual=8e-7, sensor=3e-6, fusion=5e-6, readout=8e-6, local=1.5e-4)


def pillars(steps,points,x):
    """Use only matching LiDAR events published before this particular read.
    Each scan is transformed separately. Future and unreceived scans in the
    encoder batch are inaccessible here, including across a reset.
    """
    batch=len(steps)
    z=x.new_zeros((batch*N,1),dtype=torch.float32)
    geom=z.expand(-1,12).clone()
    encoded=[None]*batch
    for j,f in enumerate(steps):
        event=current_scan(f)
        if event is None:continue
        emb,laser,_=points[event.index]
        xy,index,keep=aligned(laser,f,event)
        pos=xy[keep]
        idx=index[keep]
        p=laser[keep]
        idx1=idx[:,None]
        count=z.new_zeros(N,1).scatter_add_(0,idx1,z.new_ones(len(idx),1))
        mask=count>0
        v=(p[:,2:3]*3.).clamp(-5.,7.)
        hi=z.new_zeros(N,1).scatter_reduce_(0,idx1,v,'amax',include_self=False)
        lo=z.new_zeros(N,1).scatter_reduce_(0,idx1,v,'amin',include_self=False)
        local=-lo.view(1,1,H,W).masked_fill(~mask.view(1,1,H,W),10.)
        def contrast(k):
            return ((hi+F.max_pool2d(local,k,1,k//2).reshape(N,1))*mask).clamp(0.,4.)
        d=(pos+20.)/.4
        moment=torch.cat([p[:,3:4],p[:,6:7],d-d.floor()-.5],1)
        avg=z.new_zeros(N,4).index_add_(0,idx,moment)/count.clamp_min(1.)
        sl=slice(j*N,(j+1)*N)
        geom[sl]=torch.cat([mask.float(),count.log1p(),lo,hi,hi-lo,avg,contrast(3),contrast(9),contrast(17)],1)
        # Autograd saves each scatter result. Slices of one shared in-place
        # buffer would invalidate the earlier saved versions.
        encoded[j]=z.new_zeros(N,128).scatter_reduce(0,idx1.expand(-1,128),emb[keep].float(),
                                                     'amax',include_self=False)
    return geom.view(batch,N,12),torch.stack([v if v is not None else z.new_zeros(N,128) for v in encoded])


class ReusePillars(Additions):
    def forward(self,out,geo):
        metric,gate,flat=relief(geo)
        old=out['surface'].float()
        chart=out['chart'].float()
        hints=torch.cat([old/5,chart/5,out['confidence'][...,None],out['observed'][...,None].float(),
                         out['history'][...,None].float()],-1)
        x=self.context(out['feature'])
        mid=self.detail(torch.cat([x,geo,metric,hints],-1))
        score=self.obstacle(torch.cat([mid,metric],-1)).squeeze(-1).float()
        # A raised return may promote a missed obstacle, never silently release one.
        # The region of interest is the *prediction* with a margin at the road edge.
        hint=edge_hint(chart[...,0])
        allowed=gate&(hint[...,0]>.35)
        other=old[...,[0,1,3]].amax(-1)
        candidate=torch.maximum(old[...,2],other+score)
        raised=torch.where(allowed, candidate,old[...,2])
        surface=torch.stack([old[...,0],old[...,1],raised,old[...,3]],-1)
        # Only bridge gaps, cannot erase existing boundary pixels.
        amount=cells(self.line(grid(torch.cat([mid,hint],-1)))).squeeze(-1).float()
        edge=chart[...,1]+F.softplus(amount).clamp_max(8)
        area=torch.stack([chart[...,0],edge,chart[...,2]],-1)
        return dict(surface=surface,chart=area,score=score,flat=flat,eligible=gate,
                    support=geo[...,0]>0,allowed=allowed,edge=edge)




def arrivals(f):
    # The image bank is vectorised across time. Never iterate over its keys to
    # decide visibility. Use only the most recent eligible event per camera.
    current={}
    for w in f.writes:
        if w.published>f.deadline:
            continue
        for e in w.items:
            m=e.source
            if m<4 and e.cap<=w.cutoff and 0<=f.deadline-e.cap<=TTL[m]:
                if m not in current or e.cap>current[m].cap:
                    current[m]=e
    return current.values()


def project(writer,f,bank,detail):
    total=writer.xy.new_zeros(N,96)
    count=total.new_zeros(N,1)
    for e in arrivals(f):
        key=e.index,e.source
        d=bank[e.index,4][1][e.source] if e.depth else None
        xy=rotxy(writer.xy,relative(e.pose,f.pose))
        uv,mask=writer.optical(xy,e,None,d)
        # Optical grid has 4 px of vertical padding. The detail CNN sees
        # unpadded 480x270 input at stride 4, centred on pixels 0,4,8,...
        x,y=uv.unbind(-1)
        raw=torch.stack((((x+1)*240+1.5)/240-1,(((y+1)*256-4)*270/504+1.5)/136-1),-1)
        def take(field,g):
            return (bilinear(field,g)*mask[...,None]).sum(1)
        total=total+torch.cat((take(bank[key][0][...,32:],uv),take(detail[key],raw)),1)
        count=count+mask.sum(1,keepdim=True)
    return total/count.clamp_min(1.),count[:,0]>0


class LocalRead(nn.Module):
    def __init__(self,width=16):
        super().__init__()
        self.q=nn.Sequential(nn.LayerNorm(C),nn.Linear(C,width))
        self.kv=nn.ModuleList(nn.Sequential(nn.LayerNorm(n),nn.Linear(n,2*width)) for n in (96,140,C))
        self.bias=nn.Parameter(torch.zeros(3,3))
        self.out=nn.Linear(width,C,bias=False)
        self.gain=nn.Parameter(torch.tensor(.01))

    def forward(self,x,live,*sources):
        q=self.q(x).float()
        scores,values=[],[]
        for i,((v,mask),proj) in enumerate(zip(sources,self.kv,strict=True)):
            a=grid(proj(v).float().masked_fill(~mask[...,None],0.))
            m=grid(mask[...,None].float())
            for j,k in enumerate((1,2,4)):
                # Exclude missing observations from both keys and values.
                if k==1:
                    fields=a
                    valid=m
                else:
                    n=F.avg_pool2d(m,k)
                    fields=F.interpolate(F.avg_pool2d(a,k)/n.clamp_min(1./(k*k)),scale_factor=k)
                    valid=F.interpolate(n,scale_factor=k)
                key,value=cells(fields).chunk(2,-1)
                score=(q*key).sum(-1)/math.sqrt(q.shape[-1])+self.bias[i,j]
                scores.append(score.masked_fill(cells(valid)[...,0]==0,-torch.inf))
                values.append(value)
        logits=torch.stack(scores,-1)
        ok=live&torch.isfinite(logits).any(-1)
        weight=logits.masked_fill(~ok[...,None],0.).softmax(-1)*ok[...,None]
        z=sum(v*w for v,w in zip(values,weight.split(1,-1)))
        return x+self.gain*self.out(z).float(),weight.detach().sum((0,1))


class Perception(nn.Module):
    def __init__(self,device):
        super().__init__()
        base,head,_=load_model(START,'cpu')
        self.net=base.requires_grad_(True)
        self.refine=ReusePillars()
        self.refine.load_state_dict(head.state_dict())
        for module in (base.lanes,base.decode,base.forecast,base.lidar.projection,base.planner):
            module.requires_grad_(False)
        base.visual.set_grad_checkpointing(True)
        base.writer.checkpoint_writes=True
        base.writer.fast=device=='cuda'
        self.register_buffer('scale',torch.tensor(float(read(SCALE)['scale'])))
        self.local=LocalRead()
        self.decode=nn.Sequential(nn.Linear(64+12+7,48),nn.LayerNorm(48),nn.SiLU())
        self.heads=nn.ModuleDict({k:nn.Linear(48,1) for k in ('road','edge','occ','height','free')})
        for name,head in self.heads.items():
            nn.init.normal_(head.weight,std=.004)
            nn.init.constant_(head.bias,-2.5 if name=='height' else 0.)
        self.to(device)

    def forward(self,raw,state=None):
        steps,cams,scans,depth=raw
        net=self.net
        # Reuse ACS12's exact preprocessing and activations, without invoking
        # V1.10's inference-only detached publish hook on the outer module.
        chunks=[]
        hook=net.detail.register_forward_hook(lambda m,a,v:chunks.extend(v.movedim(1,-1).unbind()))
        try:
            images,geometry=net.images(cams)
        finally:
            hook.remove()
        details=dict(zip(cams,chunks,strict=True))
        bank,points=NativeACS.encode(net,{},scans,depth)
        bank.update(images)
        packets,values,stamps,history,current=[],[],[],[],[]
        for f in steps:
            if f.reset:
                state=None
            packets.append(net.fusion.packet(f,state,net.writer,bank,None))
            hx,hs=net.writer.snapshot(state,f)
            history.append((hx,(hs>=0).any(1)))
            current.append(project(net.writer,f,bank,details))
            for w in f.writes:
                if w.published<=f.deadline:
                    state=net.writer.publish(state,w,bank)
            x,s=net.writer.snapshot(state,f)
            values.append(x)
            stamps.append(s)
        obs=torch.stack(values)
        stamp=torch.stack(stamps)
        ages=torch.stack([net.writer.ages(f.deadline,s) for f,s in zip(steps,stamps)])
        live=(stamp>=0).any(2)
        fresh=(stamp==stamp.new_tensor([f.cap for f in steps])[:,None,None]).any(-1)
        ego=obs.new_tensor([(*f.ego,*f.motion) for f in steps])
        fused,_,_=net.fusion(obs,net.writer.pos,ages,packets,ego)
        x=torch.where(live[...,None],fused,obs)
        geo,emb=pillars(steps,points,x)
        def stack(rows):
            return tuple(torch.stack(v) for v in zip(*rows))
        sources=(stack(current),(torch.cat([geo,emb],-1),geo[...,0]>0),stack(history))
        if self.training and torch.is_grad_enabled():
            x,support=checkpoint(self.local,x,live,*sources,use_reentrant=False)
        else:
            x,support=self.local(x,live,*sources)
        hidden=cells(net.spatial(grid(x)))
        out=dict(feature=x,chart=net.chart(hidden).float(),surface=net.surface(hidden).float(),
                 frames=steps,points=points,observed=fresh,history=live&~fresh,
                 confidence=((1-ages[...,:5])*ages[...,5:]).amax(2).clamp(0,1))
        out.update(net.evidence.decode(out,geo,emb))
        fine=self.refine(out,geo)
        road,edge,divider=out['chart'].unbind(-1)
        edge=edge+self.scale*(fine['edge']-edge)
        u,free,occ,off=fine['surface'].unbind(-1)
        latent=self.decode(torch.cat([hidden,geo,out['surface']/5,out['chart']/5],-1))
        delta={k:h(latent).squeeze(-1).float() for k,h in self.heads.items()}
        road=road+delta['road']
        edge=edge+delta['edge']
        # Each residual can add *or remove* evidence. Free and occupied are
        # separately supervised. Resolve conflicts only at publication time.
        occupied=occ-torch.maximum(free,torch.maximum(off,u))+delta['occ']
        space=free-torch.maximum(occ,torch.maximum(off,u))+delta['free']
        positive=occupied>0
        clear=(space>0)&live
        label=torch.where(positive,2,torch.where(clear,1,3*(off>u))).byte()
        return dict(state=state,available=live.sum(1)>=3,observed=fresh,geometry=geometry,
                    road=road,edge=edge,divider=divider,occ=occupied,free=space,
                    height=F.softplus(delta['height']),conflict=positive&clear,
                    chart=torch.stack([road,edge,divider],-1),label=label,support=support)


def setup(device):
    torch.manual_seed(1131701)
    return Perception(device).train()


def optimizer(model,device):
    groups={k:[] for k in RATES}
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        if name.startswith('net.visual.'):g='visual'
        elif name.startswith(('net.writer.','net.fusion.')):g='fusion'
        elif name.startswith(('net.evidence.','net.surface.','net.spatial.','net.chart.','refine.')):g='readout'
        elif name.startswith('net.'):g='sensor'
        else:g='local'
        groups[g].append(p)
    return torch.optim.AdamW([dict(name=k,params=v,lr=RATES[k]) for k,v in groups.items()],
                             weight_decay=.01,fused=device=='cuda')
