"""Native ACS-BEV V1.2 student. No map, future observation or teacher arguments."""
import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from acs_native import (NativeACS,Writer,Planner,C,V,K,U,N,H,W,mlp,indices,rotxy,
                        relative,bilinear,bevgrid,TICKS)
from acs_v12_labels import BIN,GH,GW


@dataclass(frozen=True)
class Options:
    middle: bool=True
    detail: bool=True
    geometry: bool=True
    dynamic: bool=True
    environment: bool=True
    difference: bool=True
    imu: bool=True
    turn: bool=False
    # Equal-capacity control uses only present surfaces and absolute features.
    future: bool=True


def reference(ego,turn=False):
    t=torch.arange(1,7,device=ego.device,dtype=torch.float32)[None]*.5
    length=ego[:,0:1]*12*t
    theta=ego[:,1:2]*t if turn else torch.zeros_like(length)
    return torch.stack((length*torch.sinc(theta/math.pi),
                        length*.5*theta*torch.sinc(theta/(2*math.pi)).square()),-1)


def read_goal(goal,ego,seconds=.075):
    # The incoming ego-relative navigation packet is timestamped at capture.
    # Predict its local displacement to the read time from current motion only.
    a=ego[:,1]*seconds
    d=ego[:,0]*(12*seconds/40)
    x=goal[:,0]-d*torch.cos(.5*a)
    y=goal[:,1]-d*torch.sin(.5*a)
    rel=torch.stack([x*a.cos()+y*a.sin(),y*a.cos()-x*a.sin()],1)
    # Already-clipped distances cannot be recovered by rotating a clipped vector.
    coords=torch.cat([rel,rel.norm(dim=1,keepdim=True)],1).clamp(-2,2)
    return torch.cat([torch.where((goal[:,2:3]>=2),goal[:,:3],coords),goal[:,3:]],1)


class MotionWriter(Writer):
    def __init__(self,options):
        super().__init__()
        self.options=options
        self.fast=False
        self.motion=nn.Linear(C,3)
        nn.init.zeros_(self.motion.weight)
        nn.init.constant_(self.motion.bias,0)
        with torch.no_grad():
            self.motion.bias[0]=-3.

    def flow(self,value):
        raw=self.motion(value).float()
        return torch.cat([raw[...,:1],16*raw[...,1:].tanh()],-1)

    def scene(self,q,source):
        if not self.fast or not q.is_cuda:
            return super().scene(q,source)
        # Pad Q/K once to V width to enable fused BF16 SDPA. The original
        # attention temperature is defined by the unpadded 32 channels.
        k,v=source.reshape(8,4,14,4,U).mean((1,3)).reshape(112,U).split((K,V),-1)
        z=F.scaled_dot_product_attention(F.pad(q,(0,V-K))[None,None].bfloat16(),
                F.pad(k,(0,V-K))[None,None].bfloat16(),v[None,None].contiguous().bfloat16(),
                scale=1/math.sqrt(K))[0,0]
        return self.context(torch.cat((z,z.float().mean(0,keepdim=True).expand_as(z)),1)).float()*self.strength.sigmoid()

    def warp(self,old,pose,time):
        if old is None or not self.options.dynamic:
            return super().warp(old,pose,time)
        xy=rotxy(self.xy,relative(old.pose,pose))
        # Semi-Lagrangian backtrace in the old vehicle frame. The propagated
        # feature and its original capture stamps always follow the same cell.
        ix,inside=indices(xy)
        m=self.flow(old.value)[ix]
        active=inside & (old.stamp[ix]>=0).any(1)
        dt=min(.35,max(0.,(time-old.published)*1.e-6))
        xy=xy-dt*m[:,1:]*m[:,:1].sigmoid()*active[:,None]
        ix,inside=indices(xy)
        live=(old.stamp>=0)&(old.stamp<=time)&(time-old.stamp<=self.ttl)
        stamp=torch.where(inside[:,None]&live[ix],old.stamp[ix],-1)
        seen=live.any(1,keepdim=True)
        field=torch.cat((old.value*seen,seen.float()),1).view(H,W,-1)
        buf=bilinear(field,bevgrid(xy)[:,None])[:,0]
        good=(buf[:,-1:]>.001)&(stamp>=0).any(1,keepdim=True)
        value=torch.where(good,buf[:,:-1]/buf[:,-1:].clamp_min(.001),self.unknown)
        return value,torch.where(good,stamp,-1)


class ResidualPlan(Planner):
    def __init__(self):
        super().__init__()
        self.ego=mlp(6,64,C)
        self.environment=nn.Linear(7,C,bias=False)
        self.vehicle=mlp(6,64,12)
        for m in (self.head,self.vehicle):
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)

    def forward(self,value,ages,pos,ego,goal,context,options):
        prior=reference(ego,options.turn)
        car=ego.clone()
        if not options.difference:
            car[:,2:4]=0
        if not options.imu:
            car[:,4:]=0
        q=(self.query+self.ego(car)+self.intent(goal))[:,None]
        x=self.tokens(torch.cat((value,ages),-1))
        if options.environment:
            x=x+self.environment(context)
        ans=self.mha(q,x+self.position(pos)[None],x,need_weights=False)[0]
        delta=self.head(self.norm(q+ans))[:,0].view(-1,6,2).float()
        return prior+delta,prior+self.vehicle(car).float().view(-1,6,2)


class LaneField(nn.Module):
    """Predictions exist at every 0.8 m cell and bearing. Decode any subset."""
    def __init__(self):
        super().__init__()
        self.score=nn.Linear(64,BIN)
        self.bearing=nn.Embedding(BIN,24)
        self.shape=mlp(64+24,128,24+12+32)
        self.link=mlp(32+4,64,1)
        nn.init.constant_(self.score.bias,-5.)
        with torch.no_grad():
            self.shape[-1].weight[:24].mul_(.01)
            self.shape[-1].bias[:24].zero_()
        self.register_buffer('arc',torch.linspace(-6.,6.,12),persistent=False)

    def forward(self,hidden):
        tile=hidden.reshape(-1,GH,2,GW,2,64).mean((2,4)).reshape(-1,GH*GW,64)
        return tile,self.score(tile).flatten(1).float()

    def decode(self,tile,slot):
        b=torch.arange(len(slot),device=tile.device)[:,None]
        cell,angle=slot//BIN,slot%BIN
        anchor=(torch.stack([cell//GW,cell%GW],-1)+.5)*.8-20
        theta=angle*(2*math.pi/BIN)
        direction=torch.stack([theta.cos(),theta.sin()],-1)
        features=torch.cat((tile[b,cell],self.bearing(angle)),2)
        pred=self.shape(features).float()
        xy=anchor.unsqueeze(-2)+self.arc[:,None]*direction.unsqueeze(-2)
        return xy+pred[...,:24].unflatten(-1,(12,2)),pred[...,24:36].clamp(-3,3),pred[...,36:]

    def edges(self,xy,code,src,dst):
        # Ordered endpoint descriptors. src and dst are local lane row numbers.
        a,b=xy[src],xy[dst]
        d=b[...,0,:]-a[...,-1,:]
        turn=F.normalize(a[...,-1,:]-a[...,-2,:],dim=-1)-F.normalize(b[...,1,:]-b[...,0,:],dim=-1)
        return self.link(torch.cat((code[src][...,:16],code[dst][...,16:],d/10,turn),-1)).float().squeeze(-1)


class ACS12(NativeACS):
    def __init__(self,options=Options()):
        super().__init__()
        self.options=options
        self.writer=MotionWriter(options)
        self.planner=ResidualPlan()
        self.middle=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,C))
        # Real 480x270 samples, stride 4, independent of the DINO resize.
        self.detail=nn.Sequential(nn.Conv2d(3,32,5,4,2),nn.GroupNorm(8,32),nn.SiLU(),
                                  nn.Conv2d(32,32,3,1,1),nn.GroupNorm(8,32),nn.SiLU())
        self.detail_lift=nn.Conv2d(32,C,1)
        self.mix=nn.Linear(C*3,3)
        self.depth=nn.Sequential(nn.Conv2d(32+C,48,1),nn.SiLU(),nn.Conv2d(48,2,1))
        self.spatial=nn.Sequential(nn.Conv2d(C+10,64,1),nn.GroupNorm(8,64),nn.SiLU(),
                      nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.SiLU(),
                      nn.Conv2d(64,64,3,padding=2,dilation=2),nn.GroupNorm(8,64),nn.SiLU())
        self.surface=nn.Linear(64,4)
        self.chart=nn.Linear(64,3)
        self.lanes=LaneField()
        self.forecast=mlp(64,96,6*(4+16))
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None],persistent=False)
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None],persistent=False)

    def images(self,images):
        fields,geometry={},{}
        keys=list(images)
        if not keys:
            return fields,geometry
        data=torch.stack([images[k] for k in keys]).to(self.pixels.device,non_blocking=True)
        sensors=torch.tensor([k[1] for k in keys],device=data.device)
        views=self.views(sensors)
        for offset in range(0,len(keys),12):
            part=keys[offset:offset+12]
            raw=data[offset:offset+len(part)].permute(0,3,1,2).float()/255
            rgb=F.pad(F.interpolate(raw,(504,896),mode='bilinear',align_corners=False),(0,0,4,4),mode='replicate')
            mid,late=self.visual.forward_intermediates((rgb-self.mean)/self.std,
                                    indices=(5,11),norm=True,intermediates_only=True)
            late=self.adapter(late.movedim(1,-1))
            mid=self.middle(mid.movedim(1,-1)) if self.options.middle else torch.zeros_like(late)
            detail=self.detail((raw-self.mean)/self.std) if self.options.detail else raw.new_zeros((len(part),32,68,120))
            lifted=self.detail_lift(F.interpolate(detail,size=(32,56),mode='bilinear',align_corners=False)).movedim(1,-1)
            weights=self.mix(torch.cat((late,mid,lifted),-1)).float()
            if not self.options.middle:
                weights[...,1]=-1e4
            if not self.options.detail:
                weights[...,2]=-1e4
            fused=sum(f*w for f,w in zip((late,mid,lifted),weights.softmax(-1).split(1,-1)))
            if self.options.geometry:
                fine=F.interpolate(fused.movedim(-1,1),size=(68,120),mode='bilinear',align_corners=False)
                geom=self.depth(torch.cat((detail,fine),1)).float()
                geometry.update(zip(part,geom.unbind()))
                trust=F.interpolate(geom[:,1:2].sigmoid(),size=(32,56),mode='bilinear',align_corners=False)
                fused=fused*(.25+.75*trust.movedim(1,-1))
            kv=self.kv(fused+self.pixels+views[offset:offset+len(part),None,None])
            fields.update({k:(v,None) for k,v in zip(part,kv.unbind())})
        return fields,geometry

    def forward(self,raw,state=None,*,auxiliary=False):
        steps,cams,scans,depth=raw
        image_bank,geometry=self.images(cams)
        bank,points=super().encode({},scans,depth)
        bank.update(image_bank)
        values,stamps,meta=[],[],[]
        for f in steps:
            if f.reset:
                state=None
            for v in f.writes:
                if v.published>f.deadline:
                    raise ValueError('unpublished sensor version')
                state=self.writer.publish(state,v,bank)
            x,s=self.writer.snapshot(state,f)
            values.append(x)
            stamps.append(s)
            meta.append(dict(deadline=f.deadline,origin=f.pose,frame=f.frame,version=state.version if state else 0,
                             published=state.published if state else None,times=(f.deadline+TICKS).tolist()))
        X=torch.stack(values)
        stamp=torch.stack(stamps)
        ages=torch.stack([self.writer.ages(f.deadline,s) for f,s in zip(steps,stamps)])
        active=(stamp>=0).any(2).sum(1)>=3
        present=stamp==stamp.new_tensor([f.cap for f in steps])[:,None,None]
        fresh=present.any(-1)
        confidence=((1-ages[...,:5])*ages[...,5:]).amax(2).clamp(0,1)
        field=torch.cat([X,ages],-1).view(-1,H,W,C+10).movedim(-1,1)
        hidden=self.spatial(field).movedim(1,-1).reshape(-1,N,64)
        surface=self.surface(hidden).float()
        flow=self.writer.flow(X)
        environment=torch.cat([surface.softmax(-1),flow[...,:1].sigmoid(),flow[...,1:]/16],-1)
        ego=X.new_tensor([(*f.ego,*f.motion) for f in steps])
        xy,car=self.planner(X,ages,self.writer.pos,ego,read_goal(X.new_tensor([f.goal for f in steps]),ego),environment,self.options)
        tile,score=self.lanes(hidden)
        out=dict(xy=xy*active[:,None,None],vehicle=car,ego=ego,available=active,meta=meta,frames=steps,
                 feature=X,stamp=stamp,points=points,state=state,flow=flow,surface=surface,
                 chart=self.chart(hidden).float(),geometry=geometry,tile=tile,score=score,
                 observed=fresh,history=(stamp>=0).any(-1)&~fresh,confidence=confidence)
        if auxiliary:
            out['forecast']=self.forecast(hidden).view(-1,N,6,20).transpose(1,2)
        return out
