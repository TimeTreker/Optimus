"""Thirteen independently optimized late-read heads with a shared causal feature cache."""
import math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from history_acs_v130 import DIM,WIDTH,SLOTS

NAMES=['单次上帧','同格五次记忆','相邻格支持','回收迟发扫描','当前相机','跨帧图像匹配',
       '运动与时龄','加强确认凸起','加强困难负例','分源置信校准','高度与邻域一致性','空闲冲突检查','保守发布与拒判']
VERSIONS=list(range(18,31))
K=len(VERSIONS)
LR=.002
DEPTH=48


class Independent(nn.Module):
    """Batch index is the version. No weight, gradient norm or optimizer moment is shared."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(1301701)
        weights=[]
        for a,b in [(DIM,DEPTH),(DEPTH,24),(24,2)]:
            w=nn.Linear(a,b)
            weights.extend([nn.Parameter(w.weight.T.contiguous().repeat(K,1,1)),
                            nn.Parameter(w.bias.repeat(K,1,1))])
        self.params=nn.ParameterList(weights)
        masks=torch.ones((K,1,DIM))
        for i,v in enumerate(VERSIONS):
            if v<19:masks[i,:,10:50]=0
            if v<20:masks[i,:,8:50:10]=0
            if v<21:masks[i,:,9:50:10]=0
            if v<22:masks[i,:,50:55]=0
            if v<23:masks[i,:,55:62]=0
            if v<24:masks[i,:,62:]=0
        self.register_buffer('masks',masks)
        self.register_buffer('version',torch.arange(18,31).reshape(-1,1))

    def forward(self,x):
        u=x.float()
        seq=u[:,:50].reshape(-1,SLOTS,WIDTH)
        clean=torch.cat([(seq*(1-seq[:,:,9:10])).flatten(1),u[:,50:]],1)
        z=torch.cat([clean.unsqueeze(0).expand(3,-1,-1),u.unsqueeze(0).expand(K-3,-1,-1)],0)*self.masks
        z=z.clamp(-4,4)
        for i in (0,2,4):
            z=torch.baddbmm(self.params[i+1],z,self.params[i])
            if i!=4:z=F.silu(z)
        return z

    def objective(self,x,y,late):
        v=self.version
        a,b=self(x).unbind(-1)
        state,road,verified,terrain,core=y.float().T
        occ=(state==2).float().unsqueeze(0).expand_as(a)
        clear=(state==1).float().unsqueeze(0).expand_as(b)
        seq=x[:,:50].reshape(-1,SLOTS,WIDTH)
        undelayed=seq[:,:,9]==0
        first=undelayed[:,0]&(seq[:,0,1]>0)
        same=(undelayed&(seq[:,:,1]>0)).any(1)
        nearby=(undelayed&(seq[:,:,8]>0)).any(1)
        valid=torch.where(v==18,first,torch.where(v==19,same,torch.where(v==20,nearby,True)))
        # No downweighting of known road, shoulder, sidewalk or obstacle positives.
        weight=1.+(v>=25)*verified*5.+(v>=26)*(1.-occ)*((road>0)|(terrain==2))*1.5
        weight=weight*(1.+(v>=27)*late.float()*2.)
        weight=weight*valid
        ce=F.binary_cross_entropy_with_logits(a,occ,reduction='none')
        mse=(a.sigmoid()-occ).square()
        loss=ce+(.25+.75*(v>=27))*mse
        loss=loss+(v>=28)*.35*ce*(core>0)*((seq[:,:,5].sum(1)>0)&(seq[:,:,1].sum(1)>0))
        aux=F.binary_cross_entropy_with_logits(b,clear,reduction='none')
        loss=loss+(v>=29)*.25*aux+(v==30)*.40*clear*a.sigmoid().square()
        return (loss*weight).sum(1)/weight.sum(1).clamp_min(1.)


def decide(base,k,x,scores):
    """Apply only to a read with no current scan. No target or position metadata."""
    assert base.dtype==np.uint8 and np.max(base)<32
    seq=x[:,:50].reshape(-1,SLOTS,WIDTH)
    clean=seq[:,:,9]==0
    raised=seq[:,:,1]>0
    flat=seq[:,:,5]>0
    side=seq[:,:,8]
    observed=seq[:,:,0]>0
    old=base[k]&3
    views=x[:,50]>.5
    paired=(x[:,55]>.5)&(x[:,60]<.20)
    decisions=[]
    for i,v in enumerate(VERSIONS):
        mask=clean if v<21 else np.ones_like(clean)
        if v==18:mask=mask.copy();mask[:,1:]=False
        contact=raised&mask
        count=contact.sum(1)
        near=((side>0)&mask).sum(1)
        current=contact[:,:2].any(1)
        strength=((side>=2)&mask).sum(1)
        vote=count>0
        if v>=20:vote|=near>=2
        p,free=scores[i].T
        add=vote&(p>=.70)
        abstain=np.zeros(len(k),bool)
        if v>=28:
            # Non-return and measured flat ground are different. A conflicting
            # recent flat scan overrides old raised support.
            recent_flat=flat[:,:2].any(1)&~contact[:,:2].any(1)
            corroborated=(count>=2)|(current&(near>=2))|((strength>=3)&views&paired)
            add=(p>=.77)&corroborated&~recent_flat
            if v>=29:
                add&=(free<.22)&(current|((near>=3)&paired))
            if v>=30:
                strong=(count>=2)&(current|paired)&~recent_flat
                adjacent=(near>=3)&views&paired&(strength>=2)
                add=add&np.where(old==1,strong|adjacent,(p>=.93)&strong)
                # Missing current LiDAR is not proof of free space. Withdraw only
                # conflicting free cells supported by repeated physical evidence.
                abstain=(old==1)&~add&~recent_flat&(free<.55)&(p>=.30)&(strong|adjacent|((count>=1)&(near>=3)&views))
        state=old.copy()
        state[add]=2
        state[abstain]=0
        decisions.append(state)
    return np.stack(decisions)
