"""METIS V1.33. Independent observations, two local timescales, read-only SD.
The offline targets and the auxiliary depth packet never enter update() or read().
"""
from copy import copy
from dataclasses import replace
from types import SimpleNamespace
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from acs_native import H,W,N,C,Snapshot,rotxy,relative,indices,NativeACS,bevgrid,bilinear
from acs_v113 import pillars,project,grid,cells
from joint_acs_v131 import setup as base_setup,optimizer,SEED,RATES

ARCH='METIS-SPACE-33'
SCHEME='Space-33'
Z=(-.25,.20,.50,1.,1.75,2.75,4.)
BANDS=len(Z)+1
STATIC=32
FEATURES=(96,140,BANDS,STATIC)
STAMPS=(1,1,BANDS,1)
SLOW_US=12000000
SHORT_US=1200000


def independent(f):
    # The camera's visibility and write decisions cannot consult a LiDAR buffer.
    r=copy(f)
    r.writes=[replace(w,items=tuple(replace(e,depth=False) for e in w.items)) for w in f.writes]
    return r


def lidar_updates(steps,points,x,bins):
    # Every published scan can update geometric memory, including earlier captures.
    todo=[]
    slots=[[] for _ in steps]
    for i,f in enumerate(steps):
        events=[]
        for w in f.writes:
            assert w.published<=f.deadline
            for e in w.items:
                assert e.cap<=w.cutoff<=w.published
                if e.source==4 and f.deadline-e.cap<=SHORT_US:
                    events.append((e.cap,e,w))
        for cap,e,w in sorted(events,key=lambda a:a[0]):
            slots[i].append((len(todo),cap))
            todo.append(SimpleNamespace(writes=[w],index=e.index,cap=cap,deadline=f.deadline,pose=f.pose))
    if not todo:return slots,[],[]
    geo,emb=pillars(todo,points,x)
    features=torch.cat([geo,emb],-1)
    voxels=[]
    for f in todo:
        e=next(t for t in f.writes[0].items if t.source==4 and t.index==f.index)
        pts=points[e.index][1]
        xy=rotxy(pts[:,:2]*pts.new_tensor([60.,20.]),relative(f.pose,e.pose))
        idx,keep=indices(xy)
        z=torch.bucketize((pts[:,2]*3).contiguous(),bins)
        idx=idx*BANDS+z
        count=pts.new_zeros(N*BANDS).scatter_add_(0,idx,keep.float())
        voxels.append(count.view(N,BANDS).log1p())
    return slots,features,voxels


def separate(state):
    if state is None:return None,None
    assert len(state.pose)==7 and state.value.shape==(N,C+sum(FEATURES))
    main=Snapshot(state.value[:,:C],state.stamp[:,:5],state.pose[:3],state.version,state.published)
    history=(state.value[:,C:],state.stamp[:,5:],state.pose[3:6],int(state.pose[6]))
    return main,history


def pack(core,h):
    v,s,pose,t=h
    if core is None:
        core=Snapshot(v.new_zeros(N,C),s.new_full((N,5),-1),pose,-1,0)
    return Snapshot(torch.cat((core.value,v),1),torch.cat((core.stamp,s),1),
                    (*core.pose,*pose,t),core.version,core.published)


class SceneMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('bins',torch.tensor(Z))
        self.register_buffer('limits',torch.tensor([1000000,SHORT_US]+[SHORT_US]*BANDS+[SLOW_US]))
        self.slow=nn.Sequential(nn.Linear(C+96+12,64),nn.SiLU(),nn.Linear(64,STATIC))
        self.keep=nn.Sequential(nn.Linear(2*STATIC+4,32),nn.SiLU(),nn.Linear(32,1))
        self.static_read=nn.Linear(STATIC,C,bias=False)
        self.volume_read=nn.Linear(2*BANDS,C,bias=False)
        self.short_gate=nn.Sequential(nn.Linear(12+4,24),nn.SiLU(),nn.Linear(24,1))
        self.axis=nn.Sequential(nn.Linear(C+STATIC,32),nn.SiLU(),nn.Linear(32,8))
        self.aux=nn.Sequential(nn.Linear(64+STATIC+2*BANDS,64),nn.SiLU(),nn.Linear(64,BANDS+5+4+8+4))
        self.correction=nn.Linear(64+STATIC+2*BANDS,3)
        for m in [self.static_read,self.volume_read,self.correction]:
            nn.init.normal_(m.weight,std=.002)
            if m.bias is not None:nn.init.zeros_(m.bias)
        nn.init.constant_(self.keep[-1].bias,-1.)
        nn.init.constant_(self.short_gate[-1].bias,2.)

    def warp(self,old,f,writer):
        if old is None:
            return writer.xy.new_zeros(N,sum(FEATURES)),writer.xy.new_full((N,sum(STAMPS)),-1,dtype=torch.long)
        values,stamps,pose,t=old
        assert t<f.deadline
        xy=rotxy(writer.xy,relative(pose,f.pose))
        k,inside=indices(xy)
        stamp=stamps[k]
        valid=inside[:,None]&(stamp>=0)&(f.deadline-stamp<=self.limits)
        stamp=torch.where(valid,stamp,-1)
        # Interpolate static features. Nearest neighbour preserves the individual
        # height bins and the association between per-cell returns and their ages.
        fixed=bilinear(values[:,-STATIC:].view(H,W,STATIC),bevgrid(xy)[:,None])[:,0]
        short=values[k,:-STATIC]
        camera,laser,z=short.split(FEATURES[:-1],1)
        cm,lm,zm,sm=valid.split(STAMPS,1)
        return torch.cat((camera*cm,laser*lm,z*zm,fixed*sm),1),stamp

    def write(self,old,f,writer,bev,image,scans,returns,voxels):
        values,stamp=self.warp(old,f,writer)
        camera,laser,z,semantic=values.split(FEATURES,1)
        ct,lt,zt,st=stamp.split(STAMPS,1)
        img,valid,cap=image
        update=valid[:,None]&(cap>ct)
        camera=torch.where(update,img,camera)
        ct=torch.where(update,cap,ct)
        seen=update
        for idx,cap in scans:
            measurement=returns[idx]
            accept=(measurement[:,:1]>0)&(lt<cap)
            laser=torch.where(accept,measurement,laser)
            lt=torch.where(accept,cap,lt)
            occupied=voxels[idx]
            support=(occupied>0)&(zt<cap)
            z=torch.where(support,occupied,z)
            zt=torch.where(support,cap,zt)
            seen=seen|accept
        latest=torch.maximum(lt,ct)
        # No clock refresh on unobserved cells, even if fusion predicts a road.
        fresh=seen&(latest>st)
        cur=self.slow(torch.cat([bev,camera,laser[:,:12]],1)).float()
        age=(f.deadline-st).float().clamp(0,SLOW_US)/SLOW_US
        meta=torch.cat([age,update.float(),(lt>=0).float(),(st>=0).float()],1)
        gate=self.keep(torch.cat([cur,semantic,meta],1)).float().sigmoid()
        candidate=torch.where(st<0,cur,torch.lerp(semantic,cur,gate))
        semantic=torch.where(fresh,candidate,semantic)
        st=torch.where(fresh,latest,st)
        v=torch.cat([camera,laser,z,semantic],1)
        s=torch.cat([ct,lt,zt,st],1)
        return (v,s,f.pose,f.deadline)

    def read(self,h,deadline):
        v,t,_,_=h
        camera,laser,z,semantic=v.split(FEATURES,1)
        ct,lt,zt,st=t.split(STAMPS,1)
        gap=(deadline-t).float().clamp_min(0)
        age=(gap/self.limits).clamp_max(1.)
        ac,al,az,ast=age.split(STAMPS,1)
        reliability=self.short_gate(torch.cat((laser[:,:12],ac,al,ast,(ct>=0).float()),1)).float().sigmoid()
        confidence=(1-al)*reliability*(lt>=0)
        laser=laser*confidence
        camera=camera*((1-ac)*(ct>=0))
        volume=torch.cat((z*(1-az),(zt>=0)*(1-az)),1)
        slow=semantic*((st>=0)*(1-ast))
        return camera,laser,volume,slow,ct>=0,lt>=0,st>=0,confidence


class Metis(nn.Module):
    def __init__(self):
        super().__init__()
        inherited=base_setup('cpu',SEED)
        self.net=inherited.net
        self.local=inherited.local
        self.decode=inherited.decode
        self.heads=inherited.heads
        self.memory=SceneMemory()
        self.net.writer.fast=False
        self.net.writer.checkpoint_writes=False

    def update(self,raw,state=None):
        frames,cams,scans,_=raw
        steps=[independent(f) for f in frames]
        net=self.net
        # RGB and LiDAR encoders are disjoint. Depth pairing is loss-side only.
        chunks=[]
        hook=net.detail.register_forward_hook(lambda m,a,v:chunks.extend(v.movedim(1,-1).unbind()))
        try:
            images,geometry=net.images(cams)
        finally:hook.remove()
        details=dict(zip(cams,chunks,strict=True))
        bank,points=NativeACS.encode(net,{},scans,{})
        bank.update(images)
        slots,lasers,voxels=lidar_updates(steps,points,net.writer.xy,self.memory.bins)
        core,history=separate(state)
        snapshots=[]
        for j,f in enumerate(steps):
            if f.reset:core=history=None
            # The readout packet retains ego, navigation, memory, SD and location.
            # It cannot reread sensor summaries or supply SD to the observation writer.
            inputs=copy(f)
            inputs.writes=[]
            packet=net.fusion.packet(inputs,core,net.writer,{},None)
            previous,support=net.writer.snapshot(core,f)
            # Each view keeps its own capture time until it has been projected.
            views={}
            for w in f.writes:
                for e in w.items:
                    if e.source<4 and 0<=f.deadline-e.cap<=1000000:
                        views.setdefault(e.cap,[]).append((w,e))
                core=net.writer.publish(core,w,bank)
            x,s=net.writer.snapshot(core,f)
            img=x.new_zeros(N,96)
            cap=s.new_full((N,1),-1)
            for time,pairs in sorted(views.items()):
                view=copy(f)
                view.writes=[replace(w,items=(e,)) for w,e in pairs]
                value,ok=project(net.writer,view,bank,details)
                img=torch.where(ok[:,None],value,img)
                cap=torch.where(ok[:,None],time,cap)
            history=self.memory.write(history,f,net.writer,x,(img,cap[:,0]>=0,cap),slots[j],lasers,voxels)
            snapshots.append((x,s,previous,(support>=0).any(1),history,packet))
        return pack(core,history),snapshots,geometry

    def read(self,steps,snapshots):
        net=self.net
        values,stamps,history,prior,records,packets=zip(*snapshots,strict=True)
        obs=torch.stack(values)
        stamp=torch.stack(stamps)
        ages=torch.stack([net.writer.ages(f.deadline,s) for f,s in zip(steps,stamps)])
        fields=zip(*(self.memory.read(r,f.deadline) for r,f in zip(records,steps,strict=True)),strict=True)
        camera,laser,volume,slow,cm,lm,sm,confidence=map(torch.stack,fields)
        live=(stamp>=0).any(2)
        fresh=(stamp==stamp.new_tensor([f.cap for f in steps])[:,None,None]).any(-1)
        ego=obs.new_tensor([(*f.ego,*f.motion) for f in steps])
        fused,_,_=net.fusion(obs,net.writer.pos,ages,packets,ego)
        x=torch.where(live[...,None],fused,obs)
        x=x+self.memory.static_read(slow).float()+self.memory.volume_read(volume).float()
        geo,emb=laser.split([12,128],2)
        src=((camera,cm.squeeze(-1)),(laser,lm.squeeze(-1)),(torch.stack(history),torch.stack(prior)))
        if self.training and torch.is_grad_enabled():
            x,support=checkpoint(self.local,x,live,*src,use_reentrant=False)
        else:x,support=self.local(x,live,*src)
        hidden=cells(net.spatial(grid(x)))
        out=dict(feature=x,chart=net.chart(hidden).float(),surface=net.surface(hidden).float(),
                 observed=fresh,history=live&~fresh,confidence=confidence.squeeze(-1))
        out.update(net.evidence.decode(out,geo,emb))
        features=torch.cat((hidden,slow,volume),-1)
        road,edge,divider=(out['chart']+self.memory.correction(features).float()).unbind(-1)
        u,free,occ,off=out['surface'].unbind(-1)
        latent=self.decode(torch.cat([hidden,geo,out['surface']/5,out['chart']/5],-1))
        delta={k:h(latent).squeeze(-1).float() for k,h in self.heads.items()}
        road=road+delta['road']
        edge=edge+delta['edge']
        occupied=occ-torch.maximum(free,torch.maximum(off,u))+delta['occ']
        space=free-torch.maximum(occ,torch.maximum(off,u))+delta['free']
        positive=occupied>0
        clear=(space>0)&live
        label=torch.where(positive,2,torch.where(clear,1,3*(off>u))).byte()
        direction=self.memory.axis(torch.cat([obs,slow],-1)).float()
        vox,motion,future,links,elements=self.memory.aux(features).float().split([BANDS,5,4,8,4],-1)
        movable,moving,vx,vy,trust=motion.unbind(-1)
        flow=net.writer.flow(obs)
        moving=moving+flow[...,0]
        velocity=flow[...,1:]+torch.stack([vx,vy],-1)
        # Motion confidence is independent of whether the object is movable.
        p=occupied.sigmoid()
        resolved=p*trust.sigmoid()
        dynamic=resolved*moving.sigmoid()
        static=resolved*(1-moving.sigmoid())
        return dict(available=live.sum(1)>=3,observed=fresh,road=road,edge=edge,divider=divider,
                    occ=occupied,free=space,height=F.softplus(delta['height']),conflict=positive&clear,
                    chart=torch.stack([road,edge,divider],-1),label=label,support=support,
                    voxel=vox,volume=volume,movable=movable,moving=moving,trust=trust,
                    velocity=velocity,static=static,dynamic=dynamic,
                    unresolved=p-resolved,future=future,direction=direction,links=links,elements=elements,
                    known=live,static_support=sm.squeeze(-1),memory_age=ages,
                    semantic_time=torch.stack([r[1][:,-1] for r in records]))

    def forward(self,raw,state=None):
        state,records,geometry=self.update(raw,state)
        result=self.read(raw[0],records)
        return dict(result,state=state,geometry=geometry)


def setup(device,path=None):
    torch.manual_seed(1331701)
    model=Metis()
    if path is not None:
        snapshot=torch.load(path,map_location='cpu',weights_only=True)
        assert snapshot['progress']['scheme']==SCHEME
        model.load_state_dict(snapshot['model'],strict=True)
    model.net.writer.fast=device=='cuda'
    return model.to(device).train()
