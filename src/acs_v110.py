"""V1.10. Independently supervised native-resolution perception refinement."""
import torch
from torch import nn
from torch.nn import functional as F
import acs_v19 as base
from acs_v110_evidence import aligned,current_scan
from acs_native import H,W,N
from train_acs_native import amp,magnitude

RATES=dict(base.RATES,evidence=6.e-4)
AUX=dict(occupied=.90,overlap=.42,ground=.56,free_area=.30,edge_area=.46)
OTHER=[0,1,3]


def weights(stage=1):
    return dict(base.weights(stage),**AUX)


def grid(x):
    return x.view(len(x),H,W,-1).permute(0,3,1,2)


def cells(x):
    return x.permute(0,2,3,1).reshape(len(x),N,-1)


def pillars(steps,points,x):
    """Use only matching LiDAR events published before this particular read.
    Each scan is transformed separately. Future and unreceived scans in the
    encoder batch are inaccessible here, including across a reset.
    """
    batch=len(steps)
    z=x.new_zeros((batch*N,1),dtype=torch.float32)
    geom=z.expand(-1,12).clone()
    enc=z.expand(-1,128).clone()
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
        enc[sl].scatter_reduce_(0,idx1.expand(-1,128),emb[keep].float(),'amax',include_self=False)
    return geom.view(batch,N,12),enc.view(batch,N,128)


def locked(out):
    merged={k:out[k].detach() for k in ('feature','surface','chart','confidence','observed','history','available')}
    merged['points']={i:tuple(x.detach() for x in v) for i,v in out['points'].items()}
    return merged


class Perception(nn.Module):
    """An independent occupancy decision, followed by a conditional ground class."""
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,32),nn.SiLU())
        self.pillar=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,12),nn.SiLU())
        self.detail=nn.Sequential(nn.Linear(24,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.gate=nn.Linear(64,32)
        self.join=nn.Sequential(nn.Linear(32+32+12+10,64),nn.LayerNorm(64),nn.SiLU())
        self.local=nn.Sequential(nn.Conv2d(64,48,3,padding=1),nn.GroupNorm(6,48),nn.SiLU(),
                                 nn.Conv2d(48,32,3,padding=2,dilation=2),nn.GroupNorm(4,32),nn.SiLU())
        self.decision=nn.Sequential(nn.Linear(64+32+12,48),nn.SiLU(),nn.Linear(48,5))
        nn.init.normal_(self.decision[-1].weight,std=.01)
        nn.init.zeros_(self.decision[-1].bias)

    def decode(self,out,geo,emb):
        # The core BEV already contains camera/LiDAR cross-attention and temporal memory.
        x=self.context(out['feature'])
        src=self.detail(torch.cat([geo,self.pillar(emb)],-1))
        strength=self.gate(torch.cat([x,src],-1)).sigmoid()*geo[...,:1]
        old=out['surface'].float()
        hints=torch.cat([old/5,out['chart']/5,out['confidence'][...,None],
                         out['observed'][...,None].float(),out['history'][...,None].float()],-1)
        mixed=self.join(torch.cat([x,src*strength,geo,hints],-1))
        local=cells(self.local(grid(mixed)))
        delta=self.decision(torch.cat([mixed,local,geo],-1)).float()
        bg=old[...,OTHER]
        # Occupancy can occur either on or off road. Ground classes only compete
        # with each other after the independent occupied-vs-rest decision.
        occ=.35*(old[...,2]-bg.amax(-1))+delta[...,0]
        ground=bg+delta[...,1:4]
        top=ground.amax(-1)
        logits=torch.stack([ground[...,0],ground[...,1],top+occ,ground[...,2]],-1)
        area=out['chart'].float()
        chart=torch.stack([area[...,0],area[...,1]+delta[...,4],area[...,2]],-1)
        return dict(surface=logits,chart=chart,occ=occ,ground=ground)

    def forward(self,out,steps,*,compare=False):
        geo,emb=pillars(steps,out['points'],out['feature'])
        pred=self.decode(out,geo,emb)
        if compare:
            pred['plain']={'chart':out['chart'],'surface':out['surface']}
            pred['context_only']=self.decode(out,torch.zeros_like(geo),torch.zeros_like(emb))
        return pred


def publish(module,args,out):
    if not module.training:
        out.update(module.evidence(locked(out),out['frames'],compare=getattr(module,'ablate',False)))
    return out


def install(model,device):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device=='cuda' else []):
        torch.manual_seed(1101701)
        model.evidence=Perception().to(device)
    model.register_forward_hook(publish)
    return model


def setup(device):
    model,teacher,points=base.setup(device)
    return install(model,device),teacher,points


def load_model(path,device='cpu'):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    s=ck['progress']
    assert s['scheme']=='V1.10'
    old=base.old
    net=old.student()
    net.planner=old.NoTrajectory()
    net=install(base.install(old.replace_head(old.extend(net,'cpu'),'cpu'),'cpu'),'cpu')
    net.load_state_dict(ck['model'],strict=True)
    net.writer.fast=device=='cuda'
    return net.to(device).eval(),s['steps'],s['trained']


def optimizer(net,device):
    net.evidence.requires_grad_(False)
    opt=base.optimizer(net,device)
    net.evidence.requires_grad_(True)
    opt.add_param_group(dict(name='evidence',params=list(net.evidence.parameters()),lr=RATES['evidence']))
    return opt


def finish(net,opt,count):
    if not count:return None
    separate=('detail','stability','evidence')
    blocks=[[p for g in opt.param_groups if g['name'] not in separate for p in g['params']]]
    blocks.extend(g['params'] for g in opt.param_groups if g['name'] in separate)
    assert len(blocks)==4
    norms=[]
    for block in blocks:
        grads=[p.grad for p in block if p.grad is not None]
        if grads:torch._foreach_div_(grads,count)
        norms.append(torch.nn.utils.clip_grad_norm_(block,1.,error_if_nonfinite=True))
    opt.step()
    return float(norms[0])


def losses(pred,labels,available):
    device=available.device
    state=labels['state'][:,0].to(device).long()
    maps=labels['maps'].to(device)
    valid=(labels['valid'][:,0].to(device)&available)[:,None]
    core=valid&maps[...,0].bool()
    known=core&(state>0)
    weight=valid.float()*torch.where(core,1.,.25)
    occupied=state==2
    free=state==1
    # Balance positives independently of the number of background cells in a
    # window. Damp sparsely labelled positives rather than dividing by one.
    def mean(value,w,floor=1.):
        return (value*w).sum()/w.sum().clamp_min(floor)
    def dice(prob,t,m):
        t=t.float()
        return 1.-(2*(prob*t*m).sum()+1)/(((prob+t)*m).sum()+1)
    z=pred['occ'].float()
    neg_w=weight*z.new_tensor([.025,1.,0.,1.])[state]
    pos_w=occupied*weight
    pos=mean(F.softplus(-z),pos_w,12*len(state))
    neg=mean(F.softplus(z),neg_w)
    occ=.26*pos+.74*neg
    hit=dice(z.sigmoid(),occupied,known)
    gc=pred['ground'].float()
    ce=F.cross_entropy(gc.transpose(1,2),state.clamp(max=2),reduction='none') # index 2 is off-road
    gw=weight*z.new_tensor([.02,1.,0.,.7])[state]
    ground=mean(ce,gw)
    free_area=dice((1-z.sigmoid())*gc.softmax(-1)[...,1],free,known)
    edge=maps[...,2].float()
    edge_z=pred['chart'][...,1]
    border=.55*mean(F.binary_cross_entropy_with_logits(edge_z,edge,reduction='none'),core*(1+edge*2))+.45*dice(edge_z.sigmoid(),edge,core)
    return dict(occupied=occ,overlap=hit,ground=ground,free_area=free_area,edge_area=border)


def backward(models,clip,batch,state,device,stage=1,audit=False):
    # The original trunk is trained in full. Its objective, optimizer clipping
    # and memory writes are isolated from the new branch.
    net=models[0]
    capture={}
    def store(module,args,out):
        capture.update(locked(out))
    hook=net.register_forward_hook(store)
    try:
        state,d=base.backward(models,clip,batch,state,device,stage,audit)
    finally:hook.remove()
    if d['loss'] is not None:
        with amp(device):
            pred=net.evidence(capture,batch[0][0])
            terms=losses(pred,batch[-1],capture['available'])
            loss=sum(AUX[k]*v for k,v in terms.items())
        if not torch.isfinite(loss):raise FloatingPointError('non-finite perception loss')
        loss.backward()
        d['terms'].update({k:float(v.detach()) for k,v in terms.items()})
        d['loss']+=float(loss.detach())
        if audit:
            d['grads']['evidence']=magnitude(net.evidence)
            d['missing']=[k for k,p in net.named_parameters() if p.requires_grad and p.grad is None]
    return state,d
