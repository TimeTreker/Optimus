"""E: causal readout of D's latent lane queries. Only real observations populate the bank."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LAGS=(1,3,6)
TOP=24


def history_index(poses,starts):
    # poses contain only timestamps and odometry. 'starts' prevents cross-clip associations.
    ix=np.arange(len(poses))[:,None]-np.array(LAGS)[None]
    valid=ix>=np.asarray(starts)[:,None]
    ix=np.maximum(ix,0)
    p=poses[ix]
    dt=poses[:,None,0]-p[:,:,0]
    valid &=(dt>.001)&(dt<.75)
    dx,dy,angle=(poses[:,None,1:]-p[:,:,1:]).transpose(2,0,1)
    c,s=np.cos(p[:,:,3]),np.sin(p[:,:,3])
    motion=np.stack([dx*c+dy*s,dy*c-dx*s,angle,dt],2).astype('f4')
    return np.where(valid,ix,0),np.where(valid[:,:,None],motion,0.)


def nearest(line, history, scores, motion):
    # Locate supported donors first, then access the corresponding latent features.
    x,y,yaw,dt=motion.unbind(-1)
    c,s=yaw.cos(),yaw.sin()
    mat=torch.stack([c,-s,s,c],-1).reshape(*c.shape,2,2)
    prev=(history.float()-motion[:,:,None,None,:2])@mat[:,:,None]
    a,b=line.float()[:,None],prev
    # Mean squared distance at four ordered samples. Do not require the same query index.
    left=a[:,:,:,::3].flatten(-2)
    right=b[:,:,:,::3].flatten(-2)
    d2=(left.square().sum(-1,keepdim=True)+right.square().sum(-1).unsqueeze(-2)
        -2.*(left@right.transpose(-2,-1))).clamp_min(0.)*.25
    unit=lambda v:F.normalize(v[:,:,:,-1]-v[:,:,:,0],dim=-1)
    direction=unit(a)@unit(b).transpose(-2,-1)
    feasible=(direction>.82)&(d2<=6.25)&(dt[:,:,None,None]>.001)&(scores[:,:,None]>.06)
    cost=d2+.8*(1.-direction)+.3*(1.-scores[:,:,None])
    index=cost.masked_fill(~feasible,1.e5).argmin(-1)
    active=feasible.any(-1)
    i=torch.arange(len(line),device=line.device)[:,None,None]
    j=torch.arange(motion.shape[1],device=line.device)[None,:,None]
    picked=prev[i,j,index]
    residual=(picked-a).flatten(-2)
    p=scores[i,j,index]
    meta=torch.cat([residual,p[...,None],dt[:,:,None,None].expand_as(p[...,None])],-1)
    return (i,j,index),active,meta


class QueryMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,48))
        self.message=nn.Sequential(nn.Linear(48+48+26,80),nn.SiLU(),nn.Linear(80,49))
        self.fuse=nn.Sequential(nn.Linear(96,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,57))
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)
        self.link=nn.Linear(48,32)

    def forward(self,current,past,motion):
        with torch.autocast(current['center'].device.type,enabled=False):
            idx,active,z=nearest(current['center'],past['center'],past['presence'].float().sigmoid(),motion)
        now=self.query(current['query'].float())
        source=self.query(past['query'].float())[idx]
        m=self.message(torch.cat([source,now[:,None].expand_as(source),z],-1))
        weights=m[...,48].float().masked_fill(~active,-1.e5)
        null=torch.zeros_like(weights[:,:1])
        w=torch.cat([weights,null],1).softmax(1)[:,:-1]
        accumulated=(w[...,None]*m[...,:48]).sum(1)
        valid=active.any(1).float()[...,None]
        fused=self.fuse(torch.cat([now,accumulated],-1)).float()*valid
        delta=fused[...,:24].reshape(*now.shape[:2],12,2).tanh()*.85
        u,v=fused[...,25:].chunk(2,-1)
        key,value=self.link(now).float().chunk(2,-1)
        edge=(u@value.transpose(1,2)+key@v.transpose(1,2))/4.
        return dict(center=current['center'].float()+delta,left=current['left'].float()+delta,
                    right=current['right'].float()+delta,presence=current['presence'].float()+fused[...,24],
                    edges=current['edges'].float()+edge)


def compact(pred):
    i=torch.arange(len(pred['center']),device=pred['center'].device)[:,None]
    k=pred['presence'].topk(TOP).indices
    return {name:pred[name][i,k] for name in ('query','center','presence')}
