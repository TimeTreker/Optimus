"""Oriented, sensor-conditioned lane and directed-join proposals in the enlarged BEV."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

H,W,K=44,32,12
CELLS=H*W
SLOTS=CELLS*K
X,Y=np.meshgrid(np.arange(H)*2-31.,np.arange(W)*2-31.,indexing='ij')
CENTERS=np.stack([X,Y],-1).astype('f4')
# The last, half-width row is padded only inside the encoder.
CENTERS[-1,:,0]=54.5
CORE=((X>=-8)&(X<28)&(abs(Y)<16))
FAR_WEIGHT=.10


def core_hint(data,indices):
    """Raster of current sensor-originating core proposals. No target or global pose fields."""
    start=data['offsets'][indices]
    size=data['offsets'][indices+1]-start
    row=np.repeat(np.arange(len(start)),size)
    ix=start[row]+np.arange(len(row))-(np.cumsum(size)-size)[row]
    direct=data['ages'][ix]<.001
    q=data['q'][ix[direct]]
    row=row[direct]
    hint=np.zeros((len(start),H,W,8),'i1')
    for endpoint,neighbor,k in [(0,2,0),(-1,-3,4)]:
        xy=q[:,endpoint]
        cells=np.floor((xy+32.)*.5).astype('i4')
        i,j=cells.T
        tangent=(xy-q[:,neighbor])*(1 if endpoint==-1 else -1)
        tangent/=np.maximum(.01,np.linalg.norm(tangent,axis=-1,keepdims=True))
        delta=(xy-CENTERS[i,j])
        # Nonzero magnitude preserves the presence of even a centered endpoint.
        hint[row,i,j,k:k+4]=np.rint(120*np.column_stack([delta,tangent])).clip(-120,120)
    return hint


def base_rows(data,n):
    cut,j,anchor=data['counts'].T
    rows=np.flatnonzero(cut==-1)
    assert np.array_equal(j[rows],np.arange(n)) and (anchor[rows]==j[rows]).all()
    return rows


class WideGraph(nn.Module):
    def __init__(self):
        super().__init__()
        # Raw 25 cm raster pooled to 1 m, then all 4 subcells are kept as input channels.
        self.stem=nn.Sequential(nn.Conv2d(38,24,1),nn.GroupNorm(4,24),nn.SiLU())
        self.context=nn.Sequential(nn.Conv2d(24,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),
                                   nn.Conv2d(32,32,3,padding=2,dilation=2),nn.GroupNorm(4,32),nn.SiLU())
        self.dense=nn.Conv2d(32,12,1)
        nn.init.constant_(self.dense.bias,-2.7)
        self.direction=nn.Embedding(K,12)
        self.decoder=nn.Sequential(nn.Linear(32+24+12,96),nn.LayerNorm(96),nn.SiLU(),
                                   nn.Linear(96,64),nn.SiLU(),nn.Linear(64,15))
        angle=torch.cat([torch.arange(8)*math.pi/4.,torch.arange(4)*math.pi/2.])
        c,s=angle.cos(),angle.sin()
        self.register_buffer('frame',torch.stack([c,s,-s,c],1).reshape(K,2,2))
        self.register_buffer('centers',torch.from_numpy(CENTERS.copy()))
        self.register_buffer('core',torch.from_numpy(CORE.copy()))
        self.register_buffer('coordinate',self.centers[None]/40.)
        # Signed distances in a local tangent frame, initialized to short straight lanes.
        self.register_buffer('template',torch.arange(-3,4).float()[None,:,None]*torch.tensor([2.,0.]))
        self.register_buffer('scale',torch.tensor([[12.,6.],[8.,4.],[4.,2.],[1.,1.],
                                                  [4.,2.],[8.,4.],[12.,6.]]))

    def encode(self,grid,hint):
        x=F.pad(grid,(0,0,0,0,0,1)).reshape(-1,H,2,W,2,7).transpose(2,3).reshape(-1,H,W,28)
        x=torch.cat([x.float()/255.,hint.float()/120.,self.coordinate.expand(len(x),-1,-1,-1)],-1)
        early=self.stem(x.permute(0,3,1,2))
        late=self.context(early)
        return self.dense(late).permute(0,2,3,1),(early,late)

    def vectors(self,features,keys):
        early,late=features
        ix=keys.long()//K
        slot=keys.long()%K
        z=torch.cat([late.permute(0,2,3,1).reshape(-1,32)[ix],
                     early.permute(0,2,3,1).reshape(-1,24)[ix],self.direction(slot)],1)
        a=self.decoder(z)
        delta=a[:,:14].reshape(-1,7,2)*self.scale+self.template
        q=delta@self.frame[slot]+self.centers.reshape(-1,2)[ix%CELLS,None]
        return q,a[:,14]


def objective(net,grid,hint,keys,labels,weight=FAR_WEIGHT):
    logits,features=net.encode(grid,hint)
    q,quality=net.vectors(features,keys)
    pos=logits.reshape(-1)[keys.long()]
    neg=F.softplus(logits)*logits.sigmoid().square()
    # Remove the positives from the negative reduction without building a dense target.
    posneg=neg.reshape(-1)[keys.long()]
    positive=F.softplus(-pos)*(-pos).sigmoid().square()
    error=(q-labels.float()).norm(dim=-1)
    absolute=error.mean(-1)
    # Supervise fit quality separately from objectness.
    risk=F.binary_cross_entropy_with_logits(quality,(absolute.detach()<1.5).float(),reduction='none')
    vector=.55*error[:,3]+.40*torch.log1p(error).mean(1)+.08*absolute+.15*risk
    joint=(keys%K<8)
    inner=net.core.flatten()[(keys.long()//K)%CELLS]
    bycell=neg.sum((0,3))
    values=[]
    for area in (True,False):
        use=(inner==area)
        mask=net.core if area else ~net.core
        # Separate region averages and give actual joins more weight than fragments.
        count=use.sum().clamp_min(1)
        negmean=(bycell[mask].sum()-posneg[use].sum())/(len(grid)*mask.sum()*K)
        extra=use&joint
        detect=positive[use].sum()/count+.35*positive[extra].sum()/extra.sum().clamp_min(1)+180.*negmean
        part=[]
        for kind in (joint,~joint):
            v=use&kind
            part.append(vector[v].sum()/v.sum().clamp_min(1))
        values.extend([detect,*part])
    values=torch.stack(values)
    loss=values@values.new_tensor([1.,1.,.45,weight,weight,.45*weight])
    return loss,values
