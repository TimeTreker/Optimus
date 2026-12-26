"""V1.15. Sensor-only corrections of the frozen V1.13 outputs, with V1.14 replay."""
from pathlib import Path
import copy
import cv2
import torch
from torch.nn import functional as F
from acs_v114 import Calibration,Perception,START,optimizer,RATES,measures,pool
from acs_v110 import grid,cells

PREVIOUS=Path('/v114/groups/group-004.pt')


def cross(x):
    g=grid(x[...,None].float())
    return cells(torch.maximum(F.max_pool2d(g,(3,1),1,(1,0)),
                               F.max_pool2d(g,(1,3),1,(0,1))))[...,0]


def continuity(edge,candidate):
    # Only remove redundant positives whose entire 0.5 m neighbourhood
    # is covered by OTHER retained pixels. Never grow the original edge.
    stable=candidate>=0
    backed=cross(1-cross(stable))==0
    remove=(edge>=0)&~stable&backed
    return torch.where(remove,candidate,edge)


class Roadside(Calibration):
    def forward(self,base,detail,g):
        p=super().forward(base,detail,g)
        old=base['label']==2
        # Neighbouring original occupancies cannot be taken away recursively.
        neighbours=cells(F.avg_pool2d(grid(old[...,None].float()),3,1,1,divisor_override=1))[...,0]-old.float()
        cluster=neighbours>=3
        # Align the lower bound with the existing low-obstacle supervision.
        raised=p['raised']&(g[...,0]>=.18)
        promote=p['promote']&raised
        # Prefer preserving observed objects to removing a flat-looking patch.
        # Keep confident or clustered predictions. Reject only a contradictory,
        # directly observed local surface with a large score margin.
        protected=cluster|(base['occ']>1.65)|(g[...,3]>.08)
        reject=p['reject']&~protected&(p['occ']<-.85)
        label=torch.where(reject|promote,p['label'],base['label'])
        edge=continuity(base['edge'],p['edge'])
        p.update(protected=torch.where(promote,2,base['label']).byte(),
                 reject=reject,promote=promote,label=label,cluster=cluster,
                 conflict=(label==2)&(base['free']>0),edge=edge,
                 chart=torch.stack([base['road'],edge,base['divider']],-1),
                 near_rise=(g[...,7]>=.4)|p['raised'],raw_edge=p['edge'])
        return p


class Treatment(Perception):
    def __init__(self,device):
        super().__init__('cpu')
        self.branch=Roadside()
        self.uniform=copy.deepcopy(self.branch)
        state=torch.load(PREVIOUS,map_location='cpu',weights_only=True)
        assert state['progress']['trained']==40000 and state['progress']['scheme']=='V1.14'
        self.previous=Calibration()
        self.previous.load_state_dict(state['model'],strict=True)
        self.previous.requires_grad_(False)
        self.base.net.writer.fast=device=='cuda'
        self.to(device)

    def forward(self,raw,state=None):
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
        out['uniform']=self.uniform(base,features[0],evidence)
        if not self.training:
            out['previous']=self.previous(base,features[0],evidence)
        return out


def setup(device):
    cv2.setNumThreads(1)
    return Treatment(device).train()
