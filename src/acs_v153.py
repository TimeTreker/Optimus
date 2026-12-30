"""Local road intent fused on each read, never published into observation state."""
import numpy as np
import torch
from torch import nn
from acs_v12 import ACS12, TICKS, C, H, W, N, mlp
from cache_acs_v13 import pool_inputs, grid

ARCH='ACS-BEV-V1.53-road'


class RoadRead(nn.Module):
    """Spatial queries and motion attend to ordered, lane-independent road tokens."""
    def __init__(self):
        super().__init__()
        width=48
        self.sensor=nn.Linear(C+10+6,width)
        self.car=mlp(6,64,width)
        self.road=mlp(8,64,width)
        self.cross=nn.MultiheadAttention(width,4,batch_first=True)
        self.norm=nn.LayerNorm(width)
        self.inject=nn.Linear(width,C)
        self.read=mlp(width*2,96,6)
        self.motion=mlp(width*2+6,128,12)
        self.register_buffer('xy',grid(),persistent=False)
        nn.init.normal_(self.inject.weight,std=.003)
        nn.init.zeros_(self.inject.bias)
        for m in (self.read,self.motion):
            nn.init.zeros_(m[-1].bias)
            nn.init.normal_(m[-1].weight,std=.001)

    def forward(self,value,ages,ego,route):
        valid=route[...,8].bool()
        keys=self.road(route[...,:8])
        pos=self.xy[None].expand(len(ego),-1,-1)
        car=self.car(ego)
        q=self.sensor(torch.cat([value,ages,pos],-1))+car[:,None]
        h=self.cross(q,keys,keys,key_padding_mask=~valid,need_weights=False)[0]
        fused=self.norm(q+h)
        # Use only cells supported by sensors in the common readout.
        live=ages[...,5:].amax(-1,keepdim=True)
        pooled=(live*fused).sum(1)/live.sum(1).clamp_min(1.)
        shared=torch.cat([pooled,car],-1)
        goal=self.read(shared).float()
        correction=self.motion(torch.cat([shared,ego],-1)).float().view(-1,6,2)
        return self.inject(fused),goal,correction


class ACS153(ACS12):
    def __init__(self):
        super().__init__()
        self.shared=RoadRead()

    def cached(self,value,ages,ego,route,context):
        injection,goal,delta=self.shared(value,ages,ego,route)
        xy,_=self.planner(value+injection*(ages[...,5:].amax(-1,keepdim=True)>0),
                          ages,self.shared.xy,ego,goal,context,self.options)
        return xy+delta

    def forward(self,raw,state=None,*,auxiliary=False,expose_read=False):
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
        ego=X.new_tensor([(*f.ego,*f.motion) for f in steps])
        route=torch.as_tensor(np.stack([f.road for f in steps]),device=X.device)
        xy,car,hidden,surface,flow,fused=self.readout(X,ages,stamp,ego,route)
        tile,score=self.lanes(hidden)
        out=dict(xy=xy*active[:,None,None],vehicle=car,ego=ego,available=active,meta=meta,frames=steps,
                 feature=fused,stamp=stamp,points=points,state=state,flow=flow,surface=surface,
                 chart=self.chart(hidden).float(),geometry=geometry,tile=tile,score=score,
                 observed=fresh,history=(stamp>=0).any(-1)&~fresh,confidence=confidence)
        if auxiliary:
            out['forecast']=self.forecast(hidden).view(-1,N,6,20).transpose(1,2)
        if expose_read:
            out['read']=(X,ages,stamp,ego,route)
        return out

    def readout(self,X,ages,stamp,ego,route):
        value,age,_=pool_inputs(X,ages,ages[...,:1])
        injection,goal,delta=self.shared(value,age,ego,route)
        extra=injection.view(-1,H//10,1,W//10,1,C).expand(-1,-1,10,-1,10,-1)
        X=X+extra.reshape(-1,N,C)*(stamp>=0).any(2,keepdim=True)
        field=torch.cat([X,ages],-1).view(-1,H,W,C+10).movedim(-1,1)
        hidden=self.spatial(field).movedim(1,-1).reshape(-1,N,64)
        surface=self.surface(hidden).float()
        flow=self.writer.flow(X)
        environment=torch.cat([surface.softmax(-1),flow[...,:1].sigmoid(),flow[...,1:]/16],-1)
        xy,car=self.planner(X,ages,self.writer.pos,ego,goal,environment,self.options)
        xy=xy+delta
        return xy,car,hidden,surface,flow,X
