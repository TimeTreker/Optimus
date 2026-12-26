"""V1.17 causal road-margin classifier and confidence recalibration.
Inputs are V1.14/15/16 predictions and ego-aligned measurements only.
"""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from acs_v112 import area_sum
from acs_v116 import Confidence as Previous

VERSION='V1.17'
LR=.002
WEIGHTS=dict(occupancy=1.,brier=.75,edge=.12,height=.35,shoulder=.18)


class Confidence(Previous):
    def __init__(self):
        super().__init__()
        self.net[0]=nn.Linear(28,64)
        self.net[-1]=nn.Linear(16,4)

    def forward(self,x):
        u=x.float()
        # Separate vertical extent from elevation of a locally flat surface.
        ext=(u[:,1]*4).clamp(0,1)
        extra=torch.stack((ext,ext*(u[:,16]/4),u[:,20]-u[:,22],
                           (u[:,0]-u[:,1]).clamp(-.4,.4)*2.5),1)
        return self.net(torch.cat(((u*self.scale).clamp(-5,5),extra),1))


class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(1171701)
        self.temporal=Confidence()
        self.control=copy.deepcopy(self.temporal)

    def forward(self,x):
        return self.temporal(x),self.control(x)


def loss(y,logits,aux=True):
    state,w,core,edge,road,h,shoulder=y.unbind(1)
    pos=(state==2).float()
    known=state>0
    z,e,height,margin=logits.float().unbind(1)
    def avg(value,mask):
        return (value*mask).sum()/mask.sum().clamp_min(1.)
    def ce(logit,label):
        return F.binary_cross_entropy_with_logits(logit,label,reduction='none')
    terms=dict(occupancy=avg(ce(z,pos)*w,known),
               brier=avg((z.sigmoid()-pos).square()*w,known),
               edge=avg(ce(e,edge),core),
               height=avg(F.smooth_l1_loss(height,h.clamp(0,3),beta=.08,reduction='none'),(h>=0)*(1.+3*(h>=.18))),
               shoulder=avg(ce(margin,shoulder),core)*int(aux))
    return sum(WEIGHTS[k]*v for k,v in terms.items()),terms


@torch.no_grad()
def probabilities(net,x):
    return [p.float().sigmoid().cpu().numpy()[:,[0,3]] for p in net(x)]


def combine(v14,v15,v16,k,x,output,aux=True):
    for v in (v14,v15,v16):assert v.dtype==np.uint8 and (v<32).all()
    out=v16.copy()
    if not len(k):return out
    p,s=output.T
    margin=s if aux else np.zeros_like(s)
    road=(v16&4)>0
    old=(v15&3)==2
    published=(v16&3)==2
    votes=area_sum(old.astype(float),3)[k]
    paved=area_sum(road.astype(float),3)[k]
    edge=(v16[k]&8)>0
    # A flat centre does not invalidate a previously supported roadside cluster.
    # Require an independent spatial cue as well as the flat-cell prediction.
    support=(votes>=3)|((v14[k]&3)==2)|(margin>=.15)
    fringe=((~road[k])&(paved<=4))|((paved<=3)&edge&(margin>=.07))
    restore=old[k]&~published[k]&fringe&support
    out[k[restore]]=(out[k[restore]]&252)|2
    # Every new raised prediction outside the road neighbourhood needs
    # within-cell structure. Repeated high returns alone cannot certify it.
    outside=(paved==0)&~edge&(margin<.15)
    tall=(x[:,1]>=.20)&(x[:,6]>=1.09)
    reliable=(p>=.94)|((p>=.80)&(x[:,1]>=.40)&(votes>=1))
    withdraw=(~old[k])&published[k]&outside&~(tall&reliable)
    out[k[withdraw]]&=252  # never turn conflicting evidence into free space
    return out
