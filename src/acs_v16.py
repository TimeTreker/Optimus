"""V1.6 lane field. No labels, map or global coordinates enter this module."""
import math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

from acs_v12 import LaneField, BIN, GH, GW, mlp
from acs_v15 import (ROOT, WEB, inputs, digest, read, attach, setup as shared_setup,
                     load_model as shared_load, extend)
from acs_staged import student, NoTrajectory

VERSION='ACS-BEV-V1.6'
CONTROL=Path('/v15')
FIXED=CONTROL/'latest.pt'
assert (ROOT/'head-version').read_text().strip()==VERSION
assert (GH,GW,BIN)==(100,50,8)


class ExtentField(LaneField):
    """Same grid and bearing assignments. Each output has one start and one end."""
    def __init__(self,previous):
        nn.Module.__init__(self)
        self.bearing=previous.bearing
        self.link=previous.link
        i,j=torch.meshgrid(torch.arange(GH),torch.arange(GW),indexing='ij')
        centers=(torch.stack((i,j),-1).reshape(-1,2)+.5)*.8-20
        self.register_buffer('centers',centers,persistent=False)
        x,y=centers.T
        coords=torch.stack([x/36,y/16,(x-10).abs()/18,y.abs()/16,
            torch.exp(-((x-10)/.7)**2),torch.exp(-(y/1.6)**2),
            torch.sin(x/4),torch.cos(x/4),torch.sin(y/4),torch.cos(y/4)],-1)
        self.register_buffer('coords',coords,persistent=False)
        self.register_buffer('basis',torch.arange(BIN)*2*math.pi/BIN,persistent=False)
        self.register_buffer('fraction',torch.linspace(-1,1,12),persistent=False)
        self.register_buffer('ray',torch.tensor([-14.,-7.,-3.,3.,7.,14.]),persistent=False)
        self.neighbors=nn.Sequential(nn.Conv2d(64,48,3,padding=1),nn.GroupNorm(6,48),
                           nn.SiLU(),nn.Conv2d(48,32,3,dilation=2,padding=2),nn.SiLU())
        self.context=mlp(64+32+10,96,64)
        self.exist=nn.Linear(64,BIN)
        self.quality=mlp(64,48,BIN)
        self.sampling=nn.Linear(64,12)
        self.query=nn.Sequential(nn.Linear(64+10+24+6*12+3,160),nn.LayerNorm(160),nn.SiLU(),
                                 nn.Linear(160,128),nn.SiLU())
        self.length=nn.Linear(128,3)
        self.endpoints=nn.Linear(128,7)
        self.curve=nn.Linear(128,4)
        self.logdev=nn.Linear(128,12)
        self.descriptor=nn.Linear(128,32)
        with torch.no_grad():
            self.exist.bias.fill_(-5.)
            for m in [self.length,self.endpoints,self.curve,self.logdev]:
                m.weight.mul_(.02)
                m.bias.zero_()
            self.length.bias.copy_(torch.tensor([2.5,0.,-1.2]))

    def forward(self,hidden):
        b=len(hidden)
        local=hidden.reshape(b,GH,2,GW,2,64).mean((2,4)).reshape(b,GH*GW,64)
        spatial=self.neighbors(local.view(b,GH,GW,64).movedim(-1,1)).flatten(2).transpose(1,2)
        coord=self.coords.expand(b,-1,-1)
        feature=self.context(torch.cat([local,spatial,coord*3],-1))
        presence=self.exist(feature).float()
        quality=self.quality(feature).float()
        tile=torch.cat([feature.float(),self.sampling(feature).float(),presence,quality],-1)
        return tile,self.publish(tile)

    @staticmethod
    def publish(tile,with_quality=True):
        # A bounded residual in log-odds space, without changing the 0.35 threshold.
        logits=tile[...,-2*BIN:-BIN]
        if with_quality:
            logits=logits+1.6*(tile[...,-BIN:].sigmoid()-.45)
        return logits.flatten(1)

    def geometry(self,tile,slot):
        b=torch.arange(len(slot),device=tile.device)[:,None]
        cell,angle=slot//BIN,slot%BIN
        anchor=self.centers[cell]
        theta=self.basis[angle]
        axis=torch.stack([theta.cos(),theta.sin()],-1)
        # Symmetric extent to the local annotation window is one hypothesis.
        # Outside the window no spatial mask or publication quota is applied.
        margin=anchor.new_tensor([18.,16.])-(anchor-anchor.new_tensor([10.,0.])).abs()
        half=(margin/axis.abs().clamp_min(.01)).amin(-1)
        span=torch.where(half>0,(2*half).clamp(1.,48.),12.)
        pos=anchor[:,:,None]+axis[:,:,None]*self.ray[:,None]
        field=tile[...,64:76].transpose(1,2).reshape(len(slot),12,GH,GW)
        grid=((pos+20)/pos.new_tensor([40.,20.])-1).flip(-1)
        samples=F.grid_sample(field.float(),grid.float(),mode='bilinear',align_corners=False)
        rays=samples.transpose(1,2).flatten(2)
        h=self.query(torch.cat([tile[b,cell,:64],self.coords[cell]*3,self.bearing(angle),
                                rays,axis,span[...,None]/18],-1))
        gate,relative,free=self.length(h).float().unbind(-1)
        edge=span*torch.exp(.18*relative.tanh())
        length=torch.lerp(.5+49*free.sigmoid(),edge,gate.sigmoid())
        params=self.endpoints(h).float().tanh()
        center=anchor+.65*params[...,:2]
        heading=theta+.55*params[...,2]
        direction=torch.stack([heading.cos(),heading.sin()],-1)
        normal=torch.stack([-direction[...,1],direction[...,0]],-1)
        # Independent longitudinal and lateral residuals at either endpoint.
        sign=self.fraction[[0,-1]]
        a=length[...,None]*(.5*sign+.08*params[...,3:5])
        z=length[...,None]*.30*params[...,5:7]
        ends=center[:,:,None]+direction[:,:,None]*a[...,None]+normal[:,:,None]*z[...,None]
        u=self.fraction
        w0=.5*u*(u-1)
        w1=.5*u*(u+1)
        xy=(1-u.square())[:,None]*center[:,:,None]+w0[:,None]*ends[:,:,0:1]+w1[:,None]*ends[:,:,1:2]
        bend=self.curve(h).float().tanh()
        envelope=u*(1-u.square())
        delta=bend[:,:,:2,None]+bend[:,:,2:,None]*u
        xy=xy+envelope[:,None]*(delta[...,0,:,None]*direction[:,:,None]+delta[...,1,:,None]*normal[:,:,None])*length[...,None,None]*.16
        return dict(xy=xy,length=length,ends=ends,gate=gate,span=span,
                    dev=self.logdev(h).float().clamp(-3,3),code=self.descriptor(h).float())

    def decode(self,tile,slot):
        g=self.geometry(tile,slot)
        return g['xy'],g['dev'],g['code']


def replace_head(net,device):
    # Keep the V1.5 encoder, attention, association MLP and bearing initial state.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device=='cuda' else []):
        torch.manual_seed(161701)
        net.lanes=ExtentField(net.lanes).to(device)
    return net


def setup(device):
    net,teacher,points=shared_setup(device)
    return replace_head(net,device),teacher,points


def fixed():
    index=read(WEB/'groups-10k.json')
    assert index==read(CONTROL/'web/groups-10k.json')
    assert digest(FIXED.read_bytes())=='df9046caf606235b877e00b02bca38968bc46a45369c4c16c2820775f614d2f9'
    row=read(CONTROL/'web/live.json')
    assert row['arch']=='ACS-BEV-V1.5' and row['phase']=='done'
    assert row['trained']==row['frames']==10000 and row['steps']==1018 and row['slot']==41
    return row


def load_model(path,new,device='cpu'):
    if not new:
        return shared_load(path,True,device)
    ck=torch.load(path,map_location='cpu',weights_only=True)
    s=ck['progress']
    assert s['arch']==VERSION
    net=student()
    net.planner=NoTrajectory()
    replace_head(extend(net,'cpu'),'cpu')
    net.load_state_dict(ck['model'],strict=True)
    net.writer.fast=device=='cuda'
    return net.to(device).eval(),s['steps'],s['trained']
