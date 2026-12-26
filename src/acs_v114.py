"""V1.14 current sensor calibration. No labels or global coordinates in this file."""
from pathlib import Path
import copy
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from acs_v110 import cells,grid
from acs_v112 import current_scan,delivered,geometry
from acs_v113 import setup as backbone
from acs_native import N

START=Path('/v113/groups/group-004.pt')
RATES=dict(local=4.e-4)


def measures(raw):
    # Deliberately fetch only the current scan matching the published event.
    # Even if a future or delayed scan exists in the same encoder batch, it
    # cannot supply evidence to this read.
    field=np.zeros((len(raw[0]),N,14),np.float32)
    for j,f in enumerate(raw[0]):
        e=current_scan(f)
        if e is None:continue
        xyz=delivered(f,raw[2][e.index][0])
        k,x,ok=geometry(xyz)
        field[j,k,:12]=x
        field[j,k,12]=1.
        field[j,k,13]=ok
    return torch.from_numpy(field)


def pool(x,k=3):
    return cells(F.max_pool2d(grid(x[...,None]),k,1,k//2))[...,0]


class Calibration(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,16),nn.SiLU())
        self.lift=nn.Sequential(nn.Linear(16+12+14+9,32),nn.LayerNorm(32),nn.SiLU())
        self.neighbour=nn.Sequential(nn.Conv2d(32,24,3,1,1),nn.GroupNorm(4,24),nn.SiLU(),
                                     nn.Conv2d(24,16,3,1,1),nn.SiLU())
        self.occupancy=nn.Sequential(nn.Linear(48+14,24),nn.SiLU(),nn.Linear(24,1))
        self.height=nn.Sequential(nn.Linear(48+14,16),nn.SiLU(),nn.Linear(16,1))
        self.edge=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
        for m in (self.occupancy,self.height,self.edge):
            nn.init.normal_(m[-1].weight,std=.01)
            nn.init.zeros_(m[-1].bias)
        self.register_buffer('scale',torch.tensor([4.,3.,3.,10.,4.,1.,1.,1.,1.,1.,1.,1.,1.,1.]))

    def forward(self,base,detail,g):
        area=base['road'].sigmoid()
        road=pool(area)
        outside=pool(1-area)
        crossing=(road>.5)&(outside>.5)
        high,spread=g[...,0],g[...,1]
        seen=g[...,12]>0
        reliable=seen&(g[...,11]>0)
        raised=g[...,13]>0
        flat=reliable&(high.abs()<=.12)&(spread<=.12)
        # The local plane is tied to the actual sensor, not the offline fit.
        # Geometric corroboration can promote near-road repeated returns only.
        guard=raised&(road>.5)
        raw=base['label']
        old=raw==2
        signals=torch.stack([area,road,outside,base['edge'].sigmoid(),base['occ'].sigmoid(),
                             base['free'].sigmoid(),base['height'].clamp(0,3),
                             base['observed'].float(),flat.float()],-1)
        observed=g*self.scale
        z=self.lift(torch.cat([self.context(detail[...,:64]),detail[...,64:76],observed,signals],-1))
        local=torch.cat([z,cells(self.neighbour(grid(z)))],-1)
        shared=torch.cat([local,observed],-1)
        height_delta=self.height(shared).squeeze(-1).float()
        # Use learned residuals in metres only where the centre has support.
        anchor=torch.where(reliable|raised,high.clamp(0,3),base['height'])
        height=torch.where(seen,(anchor+.22*height_delta.tanh()).clamp(0,3.),base['height'])
        correction=self.occupancy(shared).squeeze(-1).float()
        occ=.6*base['occ'].clamp(-4.,4.)+correction
        # Tighten only weak fringe predictions. Protect predicted transitions
        # and positions without any stronger neighbouring boundary anchor.
        edge=base['edge']
        edge_cal=edge+self.edge(local).squeeze(-1).float()
        stable=crossing|(pool(edge)<.85)
        boundary=torch.where(stable,edge,torch.minimum(edge,torch.maximum(edge-1.8,edge_cal)))
        # Negative decisions require an observed flat centre. An actual
        # obstacle outside the predicted road is never removed for its location.
        reject=old&flat&~raised&(occ<torch.where(road>.5,-1.5,-.35))
        promote=guard&~old
        positive=(old&~reject)|guard
        # Withdraw a contradicted occupied label without inventing free space.
        # Require strong off-road evidence before publishing class 3.
        replacement=torch.where(road<.2,3,0)
        label=torch.where(positive,2,torch.where(reject,replacement,raw)).byte()
        protected=torch.where(guard,2,raw).byte()
        return dict(state=base['state'],available=base['available'],support=base['support'],
                    label=label,original=raw,protected=protected,original_chart=base['chart'],
                    original_height=base['height'],original_conflict=base['conflict'],
                    chart=torch.stack([base['road'],boundary,base['divider']],-1),
                    road=base['road'],divider=base['divider'],free=base['free'],edge=boundary,
                    boundary_score=edge_cal,occ=occ,height=height,height_delta=height_delta,
                    conflict=positive&(base['free']>0),flat=flat,seen=seen,
                    reject=reject,promote=promote,raised=raised)


class Perception(nn.Module):
    def __init__(self,device):
        super().__init__()
        model=backbone('cpu')
        ck=torch.load(START,map_location='cpu',weights_only=True)
        assert ck['progress']['trained']==40000 and ck['progress']['scheme']=='V1.13'
        model.load_state_dict(ck['model'],strict=True)
        model.net.writer.fast=device=='cuda'
        self.base=model.requires_grad_(False).eval()
        torch.manual_seed(1141701)
        self.branch=Calibration()
        self.uniform=copy.deepcopy(self.branch)
        self.to(device)

    def train(self,mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self,raw,state=None):
        # Capture the final 64-D spatial tensor plus native pillars. Frozen
        # trunk, including its observation ledger, always executes in eval mode.
        features=[]
        hook=self.base.decode.register_forward_pre_hook(lambda module,args:features.append(args[0]))
        try:
            with torch.no_grad():
                base=self.base(raw,state)
        finally:
            hook.remove()
        assert len(features)==1
        evidence=measures(raw).to(features[0].device)
        out=self.branch(base,features[0],evidence)
        # Paired control: same frozen input, same initialization and batches.
        # No shared trainable parameters, no use of its predictions in the trial.
        out['uniform']=self.uniform(base,features[0],evidence)
        return out


def setup(device):
    cv2.setNumThreads(1)
    return Perception(device).train()


def optimizer(model,device):
    return torch.optim.AdamW([dict(name=k,params=list(getattr(model,k).parameters()),lr=RATES['local'])
                              for k in ('branch','uniform')],
                             weight_decay=.01,fused=device=='cuda')
