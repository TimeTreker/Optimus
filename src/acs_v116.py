"""V1.16 local confidence. The two networks only accept delivered, ego-relative returns."""
import copy
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VERSION='V1.16'
WEIGHTS=dict(occupancy=1.,brier=.50,edge=.16,height=.40)
LR=.002
CROSS=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
K3=np.ones((3,3),'u1')


class Confidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('scale',torch.tensor([5,5,4,12,5,.5,1,1,1,.5,.5,1,1,1,.25,.25,.25,.25,3,1,1,1,1,1.]))
        self.net=nn.Sequential(nn.Linear(24,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),
                               nn.Linear(32,16),nn.SiLU(),nn.Linear(16,3))

    def forward(self,x,temporal=True):
        x=(x.float()*self.scale).clamp(-5,5)
        if not temporal:x[:,14:18]=0
        return self.net(x)


class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(1161701)
        self.temporal=Confidence()
        self.single=copy.deepcopy(self.temporal)

    def forward(self,x):
        return self.temporal(x),self.single(x,False)


def loss(y,logits):
    state,w,core,edge,road,h=y.unbind(1)
    pos=(state==2).float()
    known=state>0
    z,e,height=logits.float().unbind(1)
    def avg(value,mask):
        return (value*mask).sum()/mask.sum().clamp_min(1.)
    terms=dict(occupancy=avg(F.binary_cross_entropy_with_logits(z,pos,reduction='none')*w,known),
               brier=avg((z.sigmoid()-pos).square()*w,known),
               edge=avg(F.binary_cross_entropy_with_logits(e,edge,reduction='none'),core),
               height=avg(F.smooth_l1_loss(height,h.clamp(0,3),beta=.08,reduction='none'),(h>=0)*(1.+3*(h>=.18))))
    return sum(WEIGHTS[k]*v for k,v in terms.items()),terms


def dilate(m,k=CROSS):
    return cv2.dilate(m.astype('u1').reshape(200,100),k).ravel()>0


def band(road,old,k,edge_score):
    # Follow the predicted road contour, not a reference map. A transition
    # unsupported by a neighbouring edge cannot create a remote new contour.
    r=road.reshape(200,100).astype('f4')
    majority=cv2.GaussianBlur(r,(5,5),.95)>.5
    contour=(cv2.morphologyEx(majority.astype('u1'),cv2.MORPH_GRADIENT,CROSS)>0).ravel()
    anchors=old&dilate(contour)
    nearby=dilate(anchors,K3)
    # A single thin continuation must agree with a road transition.
    gap=contour&~dilate(old)&dilate(nearby,K3)
    side=cv2.boxFilter(old.reshape(200,100).astype('f4'),-1,(5,5),normalize=False).ravel()
    added=gap&(side>=3)
    reliable=np.zeros(len(old),bool)
    reliable[k]=edge_score>.55
    # Trim only one outer layer, anchored to retained cells. Keep isolated
    # contours and occupied centres supported by the learned edge score.
    stable=anchors|reliable
    redundant=old&~stable&dilate(anchors)&dilate(~old)&(side>=9)
    out=(old&~redundant)|added
    assert not (old&~dilate(out)).any()
    assert not (contour&dilate(old)&~dilate(out)).any()
    return out


def combine(v15,h,k,x,estimate,mode):
    """All arguments are prediction bytes or real-valued sensor evidence.
    No reference mask, scene id, route, screen crop or SD layer enters this function.
    """
    assert mode in ('trial','guard','uniform')
    assert v15.dtype==np.uint8 and (v15<32).all()
    road=(v15&4)!=0
    edge=(v15&8)!=0
    out=v15.copy()
    p,b,hhat=estimate.T
    if mode!='guard':
        trim=band(road,edge,k,b)
        out=(out&247)|(trim.astype('u1')*8)
    if not len(k):return out
    u=x.astype('f4')
    reliable=(u[:,11]>0)&(u[:,3]<.065)&(u[:,4]<.23)
    flat=reliable&(np.abs(u[:,0])<.075)&(u[:,1]<.09)&(u[:,13]==0)&(h[k]<=8)
    strict=flat&(np.abs(u[:,0])<.04)&(u[:,3]<.035)&(u[:,1]<.05)
    # Absence of a return never supports free space. A raised return at the
    # same location in the recent past vetoes removal, even alongside flat hits.
    temporal=mode!='uniform'
    repeated=((u[:,15]>=1)&(u[:,16]==0)) if temporal else np.zeros(len(k),bool)
    veto=(u[:,16]>0) if temporal else np.zeros(len(k),bool)
    near=dilate(road,np.ones((5,5),'u1'))[k]
    raw=(v15[k]&3)
    low_risk=(p<np.where(repeated,.060,.012))&(hhat<.12)
    if mode=='guard':low_risk=np.ones(len(k),bool)
    remove=(raw==2)&near&flat&(strict|repeated)&~veto&low_risk
    out[k[remove]]&=252  # withdraw to unknown, never to free
    if mode!='guard':
        # High-confidence positive recovery requires CURRENT raised evidence
        # under a reliable plane or a large within-cell vertical spread.
        corroborated=(u[:,16]>=1) if temporal else np.zeros(len(k),bool)
        raised=(u[:,13]>0)&(u[:,0]>=.23)&((u[:,11]>0)|(u[:,1]>=.25))
        promote=(raw!=2)&raised&(p>np.where(corroborated,.91,.975))&(u[:,7]>=.6)
        out[k[promote]]=(out[k[promote]]&252)|2
    return out


@torch.no_grad()
def probabilities(net,x):
    outputs=[]
    for raw in net(x):
        q=raw.float()
        q[:,:2]=q[:,:2].sigmoid()
        outputs.append(q.cpu().numpy())
    return outputs
