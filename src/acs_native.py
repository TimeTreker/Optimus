"""ACS-BEV V1.1. No legacy encoder, recurrent state, map decoder or driving policy."""
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from acs_native_stream import N,H,W,TTL,TICKS,RIG,relative,VIEWS
from train_acs_native_points import NativePoints,MODEL,DINOv3CameraEncoder,encoder_config

C=128
K=32
V=64
U=K+V


def path_encoder():
    cfg=encoder_config(MODEL,2)
    cfg['image_size']=[896,512]
    net=DINOv3CameraEncoder(cfg)
    net.load_pretrained(MODEL)
    return net.backbone


def encode_images(encoder,images,device):
    """One image per batch element, spatial tokens only. No cross-view layers."""
    if not images:
        return {}
    xs=list(images)
    outputs=[]
    for a in range(0,len(xs),8):
        rgb=torch.stack([images[k] for k in xs[a:a+8]]).to(device).permute(0,3,1,2).float()/255
        rgb=F.pad(F.interpolate(rgb,size=(504,896),mode='bilinear',align_corners=False),
                  (0,0,4,4),mode='replicate')
        rgb=(rgb-rgb.new_tensor([.485,.456,.406])[None,:,None,None])/rgb.new_tensor([.229,.224,.225])[None,:,None,None]
        x=encoder.forward_features(rgb)
        assert x.shape[1:]==(1797,384)
        outputs.extend(x[:,5:].unflatten(1,(32,56)).unbind())
    return dict(zip(xs,outputs,strict=True))


def mlp(i,h,o):
    return nn.Sequential(nn.Linear(i,h),nn.LayerNorm(h),nn.SiLU(),nn.Linear(h,o))


def rotxy(points,pose):
    x,y,a=pose
    c,s=math.cos(a),math.sin(a)
    return torch.stack((points[:,0]*c-points[:,1]*s+x,points[:,0]*s+points[:,1]*c+y),1)


def bilinear(field,grid,mode='bilinear'):
    # field H W C, grid N A 2. Torch uses column then row.
    return F.grid_sample(field.permute(2,0,1)[None].float(),grid[None].float(),
                         mode=mode,align_corners=False)[0].permute(1,2,0)


def bevgrid(xy):
    return torch.stack((xy[...,1]/20.,(xy[...,0]-20.)/40.),-1)


def indices(xy):
    ij=torch.floor((xy+20.)/.4).long()
    ok=(ij[:,0]>=0)&(ij[:,0]<H)&(ij[:,1]>=0)&(ij[:,1]<W)
    return (ij[:,0]*W+ij[:,1]).clamp(0,N-1),ok


@dataclass(frozen=True)
class Snapshot:
    value:torch.Tensor
    stamp:torch.Tensor
    pose:tuple
    version:int
    published:int

    def detach(self):
        return Snapshot(self.value.detach(),self.stamp,self.pose,self.version,self.published)


class Writer(nn.Module):
    def __init__(self,all_queries=True):
        super().__init__()
        x,y=torch.meshgrid(torch.arange(H),torch.arange(W),indexing='ij')
        xy=(torch.stack((x,y),2).flatten(0,1)+.5)*.4-20
        self.register_buffer('xy',xy,persistent=False)
        self.register_buffer('pos',torch.cat([xy/40,(xy/6).sin(),(xy/6).cos()],1),persistent=False)
        self.register_buffer('ttl',torch.tensor(TTL),persistent=False)
        self.register_buffer('heights',torch.tensor([0.,.75,1.75]),persistent=False)
        self.register_buffer('neighbours',torch.tensor([[0.,0.],[.4,0.],[-.4,0.],[0.,.4],[0.,-.4]]),persistent=False)
        self.all_queries=all_queries
        self.checkpoint_writes=True
        self.context=nn.Linear(2*V,V,bias=False)
        self.strength=nn.Parameter(torch.tensor(-2.))
        self.query=nn.Linear(C+16,K)
        self.sensor=nn.Embedding(5,K)
        self.delay=nn.Linear(1,K)
        self.offset=nn.Linear(K,6)
        self.unknown=nn.Parameter(torch.randn(C)*.02)
        self.candidate=mlp(C+V+K+1,128,C+1)
        self.gate=mlp(C*2+10,48,1)
        self.pillar=nn.Linear(C,U)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def empty(self):
        return self.unknown.expand(N,-1),torch.full((N,5),-1,dtype=torch.long,device=self.xy.device)

    def warp(self,old,pose,time):
        if old is None:
            return self.empty()
        xy=rotxy(self.xy,relative(old.pose,pose))
        ix,inside=indices(xy)
        stamps=torch.where(inside[:,None],old.stamp[ix],-1)
        stamps=torch.where((stamps>=0)&(stamps<=time)&(time-stamps<=self.ttl),stamps,-1)
        seen=((old.stamp>=0)&(time-old.stamp<=self.ttl)).any(1,keepdim=True)
        data=torch.cat((old.value*seen,seen.float()),1)
        buf=bilinear(data.view(H,W,-1),bevgrid(xy)[:,None])[:,0]
        good=(buf[:,-1:]>.001)&(stamps>=0).any(1,keepdim=True)
        out=torch.where(good,buf[:,:-1]/buf[:,-1:].clamp_min(.001),self.unknown)
        return out,torch.where(good,stamps,-1)

    def ages(self,t,stamp):
        mask=stamp>=0
        return torch.cat((torch.where(mask,(t-stamp).float()/self.ttl,1.),mask.float()),1)

    def optical(self,xy,event,offset,depth):
        # Internal left positive -> recorded CARLA camera right positive.
        cam=RIG[VIEWS[event.source]]
        m,a=cam['mount'],cam['attributes']
        yaw=math.radians(m['yaw_deg'])
        pitch=math.radians(m['pitch_deg'])
        dx=xy[:,0:1]-m['xyz_m'][0]
        dy=-xy[:,1:2]-m['xyz_m'][1]
        dz=self.heights[None]-m['xyz_m'][2]
        along=dx*math.cos(yaw)+dy*math.sin(yaw)
        z=along*math.cos(pitch)+dz*math.sin(pitch)
        right=dy*math.cos(yaw)-dx*math.sin(yaw)
        down=along*math.sin(pitch)-dz*math.cos(pitch)
        f=240/math.tan(math.radians(float(a['fov']))/2)
        gx=2*(right*f/z.clamp_min(.1)+float(a.get('principal_x_px',240)))/480-1
        gy=2*((down*f/z.clamp_min(.1)+float(a.get('principal_y_px',135)))*504/270+4)/512-1
        anchor=torch.stack((gx,gy),-1)
        sample=anchor if offset is None else anchor+offset.tanh()*offset.new_tensor([1.5/56,1.5/32])
        valid=(z>.5)&(gx.abs()<=1-1/56)&(gy.abs()<=1-1/32)
        valid=valid&(sample[:,:,0].abs()<=1-1/56)&(sample[:,:,1].abs()<=1-1/32)
        if depth is None:
            valid=valid&(self.heights==0)
        else:
            def visible(grid):
                col=(((grid[...,0]+1)*240-.5)/4).floor().long().clamp(0,119)
                row=((((grid[...,1]+1)*256-4)*270/504-.5)/4).floor().long().clamp(0,67)
                nearest=depth[row,col]
                return (z<=nearest+.75)&((self.heights==0)|((nearest-z).abs()<1.5))
            valid=valid&visible(anchor)
            if offset is not None:
                valid=valid&visible(sample)
        return sample,valid

    def scene(self,q,source):
        # A separate camera at a time. Pool image tokens only, never BEV queries.
        image=source.reshape(8,4,14,4,U).mean((1,3)).reshape(112,U)
        key,value=image.split((K,V),-1)
        z=F.scaled_dot_product_attention(q[None,None].float(),key[None,None].float(),
                                         value[None,None].float())[0,0]
        # Information from outside the optical footprint modulates local
        # proposals. It does not advance a single out-of-view timestamp.
        pooled=z.float().mean(0,keepdim=True).expand_as(z)
        return self.context(torch.cat((z.float(),pooled),1)).float()*self.strength.sigmoid()

    def write(self,previous,stamps,write,sources):
        # Global image context plus local metric writes from a shared snapshot.
        t=write.cutoff
        contributions=[]
        all_q=None
        new=stamps.clone()
        for e,(source,depth) in zip(write.items,sources,strict=True):
            m=e.source
            lag=(t-e.cap)*1.e-6
            if not 0<=t-e.cap<=TTL[m]:
                continue
            xy=rotxy(self.xy,relative(e.pose,write.pose))
            context=None
            if m<4 and self.all_queries:
                if all_q is None:
                    all_q=self.query(torch.cat((previous,self.pos,self.ages(t,stamps)),1))
                q_image=all_q+self.sensor.weight[m]+self.delay(all_q.new_full((1,1),lag))
                context=self.scene(q_image,source)
            if m==4:
                anchors=xy[:,None]+self.neighbours
                idx,ok=indices(anchors.reshape(-1,2))
                valid=ok.view(N,5)&(source[idx,U].view(N,5)>.5)
            else:
                # Base anchor and shifted sample must both pass. Unsupported
                # new cells remain eligible even without a previous timestamp.
                _,valid=self.optical(xy,e,None,depth)
            keep=torch.where(valid.any(1)&(stamps[:,m]<e.cap))[0]
            if keep.numel()==0:
                continue
            prior=previous[keep]
            if context is not None:
                q=q_image[keep]
            else:
                av=self.ages(t,stamps[keep])
                q=self.query(torch.cat((prior,self.pos[keep],av),1))
                q=q+self.sensor.weight[m]+self.delay(q.new_full((1,1),lag))
            if m==4:
                kv=source[idx.view(N,5)[keep],:U]
                valid=valid[keep]
            else:
                delta=self.offset(q).float().reshape(-1,3,2)
                grid,valid=self.optical(xy[keep],e,delta,depth)
                kv=bilinear(source,grid)
            key,value=kv.split((K,V),-1)
            logits=(key.float()*q.float()[:,None]).sum(-1)/math.sqrt(K)
            attention=logits.masked_fill(~valid,-1.e4).softmax(-1)*valid
            obs=(attention[...,None]*value).sum(1)
            if context is not None:
                obs=obs+context[keep]
            agreement=(attention*logits).sum(1,keepdim=True)
            proposal=self.candidate(torch.cat((prior,obs,q,agreement),1)).float()
            ok=valid.any(1)
            if lag>.095:
                sim=F.cosine_similarity(prior,proposal[:,:C],dim=-1)
                ok=ok&((stamps[keep].max(1).values<0)|(sim.detach()>.1))
            keep=keep[ok]
            if keep.numel()==0:
                continue
            proposal=proposal[ok]
            new[keep,m]=torch.maximum(new[keep,m],new.new_tensor(e.cap))
            contributions.append((m,keep,proposal[:,:C],proposal[:,C]-lag))
        if not contributions:
            return previous,stamps
        # Normalize captures within source, then sources within cell. A single
        # camera write needs neither a dense source table nor a softmax.
        if len(contributions)==1:
            _,cells,candidate,_=contributions[0]
        else:
            cells,reverse=torch.unique(torch.cat([v[1] for v in contributions]),return_inverse=True)
            link=reverse.split([len(v[1]) for v in contributions])
            rows=len(cells)
            candidates,ranks,masks=[],[],[]
            for sensor in sorted({v[0] for v in contributions}):
                items=[(v,link[j]) for j,v in enumerate(contributions) if v[0]==sensor]
                scores=torch.stack([p.new_full((rows,),-1.e4).index_copy(0,loc,r)
                                    for (_,_,p,r),loc in items],1)
                present=scores>-1.e4
                att=scores.softmax(1)*present
                fused=previous.new_zeros((rows,C))
                for j,((_,_,p,r),loc) in enumerate(items):
                    fused=fused.index_add(0,loc,p*att[loc,j:j+1])
                candidates.append(fused)
                ranks.append((scores*att).sum(1))
                masks.append(present.any(1))
            w=torch.stack(ranks,1).masked_fill(~torch.stack(masks,1),-1.e4).softmax(1)
            candidate=sum(p*w[:,j:j+1] for j,p in enumerate(candidates))
        prior=previous[cells]
        av=self.ages(t,stamps[cells])
        gate=self.gate(torch.cat((prior,candidate,av),1)).float().sigmoid()
        blend=torch.where((stamps[cells]>=0).any(1,keepdim=True),
                           torch.lerp(prior,candidate,gate),candidate)
        return previous.index_copy(0,cells,blend),new

    def publish(self,state,v,bank):
        if state is not None and (state.published>v.cutoff or state.version>=v.version):
            raise ValueError('stale write')
        prev,stamp=self.warp(state,v.pose,v.cutoff)
        tensors=tuple(bank[e.index,e.source] if e.source==4 or not e.depth else
                      (bank[e.index,e.source][0],bank[e.index,4][1][e.source]) for e in v.items)
        if self.checkpoint_writes and self.training and torch.is_grad_enabled():
            x,s=checkpoint(self.write,prev,stamp,v,tensors,use_reentrant=False)
        else:
            x,s=self.write(prev,stamp,v,tensors)
        return Snapshot(x,s,v.pose,v.version,v.published)

    def snapshot(self,state,step):
        if state is not None and state.published>step.deadline:
            raise ValueError('unpublished feature')
        return self.warp(state,step.pose,step.deadline)


class Planner(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Parameter(torch.randn(C)*.02)
        self.ego=mlp(2,64,C)
        self.intent=mlp(6,64,C)
        self.position=nn.Linear(6,C)
        self.tokens=nn.Linear(C+10,C)
        self.mha=nn.MultiheadAttention(C,8,batch_first=True)
        self.norm=nn.LayerNorm(C)
        self.head=mlp(C,256,12)

    def forward(self,value,ages,pos,ego,goal):
        q=(self.query+self.ego(ego)+self.intent(goal))[:,None]
        x=self.tokens(torch.cat((value,ages),-1))
        result=self.mha(q,x+self.position(pos)[None],x,need_weights=False)[0]
        return self.head(self.norm(q+result))[:,0].view(-1,6,2).float()


def remaining(traj,now,pose):
    """Read-only simulation handoff. Reject unusable or expired predictions."""
    if not traj['available'] or now<traj['deadline'] or now<traj.get('completed',traj['deadline']):
        return None
    pts=traj['xy']
    valid=[j for j,t in enumerate(traj['times']) if t>now]
    if len(valid)<2 or not torch.isfinite(pts).all():
        return None
    p=rotxy(pts[valid],relative(pose,traj['origin']))
    if not (((p[:,0]>=-20)&(p[:,0]<60)&(p[:,1].abs()<20)).all()):
        return None
    return p,[traj['times'][j] for j in valid]

class NativeACS(nn.Module):
    """The student has no access to teacher targets, map priors or future poses."""
    def __init__(self,visual=True,*,all_queries=True):
        super().__init__()
        self.visual=path_encoder() if visual else None
        if self.visual is not None:
            self.visual.requires_grad_(True)
            self.visual.set_grad_checkpointing(True)
        self.lidar=NativePoints()
        self.lidar.load_state_dict(torch.load('/points.pt',map_location='cpu',weights_only=True)['model'])
        self.adapter=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,C))
        self.views=nn.Embedding(4,C)
        self.pixels=nn.Parameter(torch.randn(32,56,C)*.01)
        self.kv=nn.Linear(C,U)
        self.writer=Writer(all_queries=all_queries)
        self.planner=Planner()
        self.decode=mlp(C,128,384)

    def train(self,mode=True):
        super().train(mode)
        if self.visual is not None:
            # Avoid stochastic position perturbations and batch-dependent
            # augmentation. eval does not disable student gradients.
            self.visual.eval()
        return self

    def encode(self,cams,scans,depth):
        device=self.pixels.device
        tokens=encode_images(self.visual,cams,device)
        bank={}
        if tokens:
            keys=list(tokens)
            view=self.views(torch.as_tensor([m for _,m in keys],device=device))
            fields=self.kv(self.adapter(torch.stack(list(tokens.values())))+
                           self.pixels+view[:,None,None])
            bank={k:(a,None) for k,a in zip(keys,fields.unbind())}
        for i,d in depth.items():
            bank[i,4]=(None,d.to(device))
        points={}
        for i,(x,cell) in scans.items():
            x,cell=x.to(device),cell.to(device)
            v=self.lidar.point(x)
            points[i]=(v,x,cell)
            pillar=v.new_zeros((N,C)).scatter_reduce(0,cell[:,None].expand_as(v),v,'amax',include_self=False)
            seen=x.new_zeros(N).scatter_(0,cell,1.)
            field=torch.cat((self.writer.pillar(pillar).float(),seen[:,None]),1)
            bank[i,4]=(field,bank.get((i,4),(None,None))[1])
        return bank,points

    def forward(self,raw,state=None):
        steps,cams,scans,depth=raw
        bank,points=self.encode(cams,scans,depth)
        snapshots=[]
        stamps=[]
        meta=[]
        for f in steps:
            if f.reset:
                state=None
            for v in f.writes:
                if v.published>f.deadline:
                    raise ValueError('future publication')
                state=self.writer.publish(state,v,bank)
            x,s=self.writer.snapshot(state,f)
            snapshots.append(x)
            stamps.append(s)
            meta.append(dict(deadline=f.deadline,origin=f.pose,frame=f.frame,
                             version=0 if state is None else state.version,
                             published=None if state is None else state.published,
                             times=(f.deadline+TICKS).tolist()))
        X=torch.stack(snapshots)
        times=torch.stack(stamps)
        ages=torch.stack([self.writer.ages(f.deadline,s) for f,s in zip(steps,stamps)])
        active=(times>=0).any(2).sum(1)>=3
        ego=X.new_tensor([f.ego for f in steps])
        goal=X.new_tensor([f.goal for f in steps])
        out=self.planner(X,ages,self.writer.pos,ego,goal)
        return dict(xy=out*active[:,None,None],available=active,meta=meta,frames=steps,
                    feature=X,stamp=times,points=points,state=state)

    @torch.no_grad()
    def predict(self,raw,state=None):
        self.eval()
        output=self(raw,state)
        plans=[dict(info,xy=xy,available=bool(on)) for info,xy,on in
               zip(output['meta'],output['xy'],output['available'],strict=True)]
        return plans,output['state']


def weighted(cost,weight):
    return (cost*weight).sum(),weight.sum(),(weight>0).sum()


def loss_terms(net,output,targets,valid,teacher_data,teacher,held,expert,*,dense=None):
    # Teacher uses only cameras and point surfaces published by this deadline
    # in the unmasked trace. No target is available to forward().
    X=output['feature']
    device=X.device
    losses={k:[] for k in ('plan','cl','mv','temp','mask')}
    plan=F.huber_loss(output['xy'],targets.to(device),reduction='none').mean(-1)
    use=valid.to(device)&output['available'][:,None]&bool(expert)
    losses['plan'].append(weighted(plan,use.float()))
    teachers,paired=teacher_data
    if dense is None:
        with torch.no_grad():
            dense=encode_images(teacher,teachers,device)
    last=None
    for j,f in enumerate(output['frames']):
        i=f.index
        if i not in paired:
            last=None
            continue
        quality,grid=(v.to(device) for v in paired[i])
        v,x,cell=output['points'][i]
        # Transform observed surface locations to the planning read origin.
        src=next(e for wr in f.writes for e in wr.items if e.index==i and e.source==4)
        pts=rotxy(x[:,:2]*x.new_tensor([60,20]),relative(f.pose,src.pose))
        idx,inside=indices(pts)
        supported=(output['stamp'][j,idx,4]==f.cap)&inside
        z=x[:,2]*3.
        high=x.new_full((N,),-100.).scatter_reduce_(0,cell,z,'amax')
        low=x.new_full((N,),100.).scatter_reduce_(0,cell,z,'amin')
        unique_surface=(high[cell]-low[cell])<.4
        # Independent geometric agreement on low, locally flat returns only.
        ground=(z.abs()<.28)&unique_surface&supported
        if last is not None and not f.reset:
            before,oldz,oldpose,oldtime=last
            prev,ok=indices(rotxy(pts,relative(oldpose,f.pose)))
            match=ground&ok&((oldz[prev]-z).abs()<.10)&(f.cap-oldtime<=150000)
            a=net.decode(X[j,idx]).float()
            with torch.no_grad():
                b=net.decode(before[prev]).float()
            losses['temp'].append(weighted((a-b).abs().mean(1),match.float()))
        heights=x.new_full((N,),-100.).scatter_reduce_(0,idx,torch.where(ground,z,-100.),'amax')
        last=X[j].detach(),heights,f.pose,f.cap
        if not any((i,k) in dense for k in range(4)):
            continue
        with torch.no_grad():
            features=torch.stack([bilinear(dense[i,k],grid[k,:,None])[:,0] if (i,k) in dense
                                  else x.new_zeros((len(idx),384)) for k in range(4)])
            weight,best=quality.max(0)
            tgt=features[best,torch.arange(len(idx),device=device)]
        cl=1-F.cosine_similarity(net.lidar.projection(v).float(),tgt,dim=-1)
        losses['cl'].append(weighted(cl,weight))
        seen=quality*quality.new_tensor(f.live[:4])[:,None]
        pred=net.decode(X[j,idx]).float()
        if held>=0 and (i,held) in dense:
            # Same surface visible from a second, unmasked camera.
            overlap=quality[held]*seen.max(0).values*unique_surface*supported
            mv=1-F.cosine_similarity(pred,features[held],dim=-1)
            losses['mv'].append(weighted(mv,overlap))
        # Missing RGB targets only where a current measured surface is present.
        absent=quality*(1-quality.new_tensor(f.live[:4])[:,None])
        strength,k=absent.max(0)
        missing=features[k,torch.arange(len(idx),device=device)]
        losses['mask'].append(weighted((pred-missing).abs().mean(-1),strength*supported*unique_surface))
    result={}
    counts={}
    for name,pairs in losses.items():
        if not pairs:
            continue
        cost,w,n=map(sum,zip(*pairs))
        counts[name]=int(n)
        if counts[name]:
            result[name]=cost/w.clamp_min(1.e-6)
    return result,counts


def objective(terms,stage='p5'):
    weight=dict(plan=1.,cl=.10,mv=.04,temp=.02,mask=.03)
    keys={'p2':('cl','mv'),'p3':('cl','mv','temp','mask'),'p4':('plan',),'p5':tuple(weight)}
    parts=[weight[k]*terms[k] for k in keys[stage] if k in terms]
    return sum(parts) if parts else None
