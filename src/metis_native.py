"""Native resolution MetisBEV branch and trainable directed lane decoder."""
import torch
from torch import nn
from torch.nn import functional as F


class NativeMetisBEV(nn.Module):
    def __init__(self,size):
        super().__init__()
        assert size in (128,256)
        self.size=size
        self.sensor=nn.Conv2d(6,16,3,padding=1)
        self.temporal=nn.Linear(32,16)
        self.context=nn.Linear(24,24)
        self.fusion=nn.Sequential(nn.Linear(72,48),nn.LayerNorm(48),nn.SiLU())

    def dense(self,raw):
        # Raw sensor support in NHWC order. Used for parity tests and inspection.
        assert raw.shape[1:]==(self.size,self.size,6)
        return F.silu(self.sensor(raw.permute(0,3,1,2).float()/255.)).permute(0,2,3,1)

    def sparse(self,patches):
        # Same parameters as dense(), flattened in spatial / input-channel order.
        kernel=self.sensor.weight.permute(0,2,3,1).flatten(1)
        return F.silu(F.linear(patches.flatten(-2).float()/255.,kernel,self.sensor.bias))

    def forward(self,patches,context):
        # 12 points x 3 locations (centre and two margins) x 2 odometry-aligned frames.
        h=self.sparse(patches)
        valid=patches.amax((-1,-2),keepdim=False)>0
        h=h*valid.unsqueeze(-1)
        fused=h[...,0,:]+F.silu(self.temporal(h.flatten(-2)))
        semantic=F.silu(self.context(context.float()))
        return self.fusion(torch.cat([fused.flatten(-2),semantic],-1))


class LaneDecoder(nn.Module):
    def __init__(self,xdim,rdim):
        super().__init__()
        self.point=nn.Sequential(nn.Linear(48,24),nn.SiLU())
        self.lane=nn.Sequential(nn.Linear(xdim+12*24,128),nn.LayerNorm(128),nn.SiLU(),
                                nn.Linear(128,96),nn.SiLU())
        self.geometry=nn.Linear(96,24)
        self.local=nn.Linear(24,2)
        self.confidence=nn.Linear(96,1)
        self.end=nn.Linear(96,32)
        self.directed=nn.Sequential(nn.Linear(rdim+64,64),nn.SiLU(),nn.Linear(64,32),
                                    nn.SiLU(),nn.Linear(32,1))
        for block in (self.geometry,self.local):
            nn.init.normal_(block.weight,std=.001)
            nn.init.zeros_(block.bias)

    def forward(self,points,x,pair,r):
        local=self.point(points)
        h=self.lane(torch.cat([local.flatten(1),x.float()],1))
        offsets=(self.geometry(h).reshape(-1,12,2)+self.local(local)).tanh()
        scale=offsets.new_tensor([3.6,1.4])
        confidence=self.confidence(h).squeeze(1)
        node=self.end(h)
        a,b=pair[:,:2].long().T
        edge=self.directed(torch.cat([r.float(),node[a],node[b]],1)).squeeze(1)
        return offsets*scale,confidence,edge


class NativeLaneModel(nn.Module):
    def __init__(self,size,xdim,rdim):
        super().__init__()
        self.bev=NativeMetisBEV(size)
        self.head=LaneDecoder(xdim,rdim)

    def forward(self,grid,context,x,pair,r):
        return self.head(self.bev(grid,context),x,pair,r)


def losses(pred,y,z,r):
    d,incident,support,hidden=y[:,24:].T
    delta,logits,edge=pred
    residual=delta-y[:,:24].reshape(-1,12,2)
    err=torch.linalg.vector_norm(residual,dim=-1)
    mean=err.mean(1)
    score=(mean-1.).mul(6.).sigmoid()+.65*(mean-.5).mul(8.).sigmoid()
    weight=(d<=4.2).float()*(1.+1.6*incident)*(1.+1.8*hidden)*torch.where(d>2.,.42,1.)
    geo=F.smooth_l1_loss(residual,torch.zeros_like(residual),beta=.45,reduction='none').mean((1,2))
    geometry=((geo+.16*err[:,[0,-1]].mean(1)+.23*score)*weight).sum()/weight.sum().clamp_min(1.)
    conf=F.binary_cross_entropy_with_logits(logits,(d<=1.).float())
    known=z>=0
    risk=F.binary_cross_entropy_with_logits(edge,z.float().clamp_min(0.),reduction='none')
    link=(risk*known*(1.+2.*(1.-r[:,2].float()))).sum()/known.sum().clamp_min(1)
    return torch.stack([geometry,conf,link])
