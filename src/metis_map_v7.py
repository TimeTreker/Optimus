"""V7 reads only published V6 geometry, provenance, directed edges and odometry."""
import numpy as np
import torch
from torch import nn
from metis_v2 import normalize
from metis_map_v4 import axes, junctions
from metis_map_v5 import LOW,HIGH
from metis_map_v6 import margins

LAGS=(0,1,4,9,16,24,30)
SEED=21221


def pairs(offset,reference):
    size=np.diff(offset)[reference]
    a=np.repeat(np.arange(len(size)),size)
    b=offset[reference[a]]+np.arange(len(a))-(size.cumsum()-size)[a]
    return a,b


def odometry(old,now):
    diff=now[:,4:]-old[:,4:]
    a=old[:,6]
    c,s=np.cos(a),np.sin(a)
    x,y,u=diff.T
    c1,s1=np.cos(u),np.sin(u)
    return np.stack([x*c+y*s,y*c-x*s],1).astype('f4'),np.stack([c1,-s1,s1,c1],1).reshape(-1,2,2).astype('f4')


def history(data,poses,node,q,basis,lag):
    cut,at,anchor=data['counts'].T
    # A recovered stream starts cold. Its measured source frames belong to that branch only.
    hidden=at>anchor
    cold=(cut>0)&~hidden
    src=anchor-lag
    valid=(src>=0)&(~cold|(src>=cut+20))&((lag>0)|hidden)
    src=src.clip(0)
    dest=poses[at]
    dt=(dest[:,0]-poses[src,0]).astype('f4')
    valid &= (dt>0)&(dt<=3.1001)
    rows=np.nonzero((cut==-1)|cold)[0]
    index={(int(c) if c>0 else -1,int(t)):i for i,c,t in zip(rows,cut[rows],at[rows])}
    lookup=np.array([index.get((int(c) if flag else -1,int(t)),-1)
                     for flag,c,t in zip(cold,cut,src)],dtype='i4')
    assert (lookup[valid]>=0).all()
    lookup=lookup.clip(0)
    assert (at[lookup[valid]]<=anchor[valid]).all()
    assert np.all(~cold[valid]|(cut[lookup[valid]]==cut[valid]))
    delta,rot=odometry(poses[src],dest)
    n=len(q)
    a,b=pairs(data['offsets'],lookup[node])
    ok=valid[node[a]]&(data['ages'][b]<=.001)
    a,b=a[ok],b[ok]
    t=node[a]
    # Endpoint and midpoint agreement in target coordinates. No feedback from a hallucinated line.
    pts=q[:,(0,5,11)]
    moved=(pts[b]-delta[t,None])@rot[t]
    cos=(normalize(moved[:,-1]-moved[:,0])*basis[a,:,0]).sum(1)
    d=np.linalg.norm(moved-pts[a],axis=2)
    lateral=np.abs(((moved-pts[a])*basis[a,None,:,1]).sum(2)).mean(1)
    cost=d.mean(1)+.35*lateral+.7*(1.-cos)
    ok=(cos>.8)&(lateral<1.65)&(cost<4.8)
    a,b,cost=a[ok],b[ok],cost[ok]
    forward=np.full(n,np.inf,'f4')
    np.minimum.at(forward,a,cost)
    use=cost==forward[a]
    a,b,cost=a[use],b[use],cost[use]
    idx=np.full(n,-1,'i4')
    idx[a]=b
    a=np.flatnonzero(idx>=0)
    b=idx[a]
    # A source may be used by different windows but only once within one prediction.
    key=node[a]*np.int64(n)+b
    order=np.lexsort((a,forward[a],key))
    if len(order):
        keep=order[np.r_[True,np.diff(key[order])!=0]]
        a,b=a[keep],b[keep]
    idx.fill(-1)
    idx[a]=b
    t=node[a]
    aligned=(q[b]-delta[t,None])@rot[t]
    weight=np.exp(-.45*forward[a]-.32*dt[t])
    return idx,a,aligned,weight


def features(data,poses):
    off=data['offsets']
    cut,at,anchor=data['counts'].T
    assert (at>=anchor).all() and np.all(np.diff(poses[:,0])>0)
    q=data['q']
    n=len(q)
    node=np.repeat(np.arange(len(cut)),np.diff(off))
    basis=axes(q)
    u,v,_=data['edge'].T
    keys=np.sort(u.astype('i8')*n+v)
    a,b=pairs(off,node)
    gap=q[b,0]-q[a,-1]
    d=np.linalg.norm(gap,axis=1)
    unit1=normalize(q[:,-1]-q[:,-3])
    unit2=normalize(q[:,2]-q[:,0])
    cos=(unit1[a]*unit2[b]).sum(1)
    exists=np.isin(a*n+b,keys,kind='sort')
    candidate=(a!=b)&(exists|((d<=3.)&(cos>.05)))
    a,b,d,cos,exists=[x[candidate] for x in (a,b,d,cos,exists)]
    pair=np.column_stack([a,b,exists])
    ctx=junctions(q,pair,basis)
    sums=np.zeros_like(q)
    square=np.zeros_like(q)
    longest=np.zeros_like(q)
    weight=np.zeros(n,'f4')
    best=np.zeros(n,'f4')
    votes=np.zeros(len(a),'f4')
    counts=np.zeros(len(a),'f4')
    for k in LAGS:
        ids,i,old,w=history(data,poses,node,q,basis,k)
        delta=(old-q[i])@basis[i]
        sums[i]+=delta*w[:,None,None]
        square[i]+=delta**2*w[:,None,None]
        score=np.linalg.norm(old[:,0]-old[:,-1],axis=1)+.5*w
        improve=score>best[i]
        best[i[improve]]=score[improve]
        longest[i[improve]]=delta[improve]
        weight[i]+=w
        both=(ids[a]>=0)&(ids[b]>=0)
        counts+=both
        codes=ids[a].astype('i8')*n+ids[b]
        votes+=both & np.isin(codes,keys,kind='sort')
    mean=sums/np.maximum(weight[:,None,None],1.e-6)
    std=np.sqrt(np.maximum(0,square/np.maximum(weight[:,None,None],1.e-6)-mean**2))
    dt=data['delta'][node]
    age=data['ages']
    origin=(data['origin']-q)@basis
    length=np.linalg.norm(q[:,0]-q[:,-1],axis=1)
    def flat(x):
        return x.reshape(n,-1)
    x=np.column_stack([flat(q)/16.,flat(origin)/3.,flat(mean),flat(std),flat(longest)/3.,
                       flat(margins(q)).clip(0,5)/5.,weight/4.,dt[:,:2]/6.,dt[:,2:],
                       age,basis[:,:,0],length/16.,ctx])
    r=np.column_stack([d,cos,exists,votes/4.,counts/4.,votes/np.maximum(1,counts),
        np.einsum('ni,nij->nj',q[b,0]-q[a,-1],basis[a]),length[a]/16.,length[b]/16.,
        weight[a]/4.,weight[b]/4.,age[a],age[b],dt[a,3],unit1[a],unit2[b],
        q[a,-1]/16.,q[b,0]/16.,mean[a,-1],mean[b,0]])
    return x.astype('f4').clip(-6,6),pair.astype('i4'),r.astype('f4').clip(-6,6),weight


class MemoryHead(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(width,96),nn.LayerNorm(96),nn.SiLU(),
                                 nn.Linear(96,64),nn.SiLU(),nn.Linear(64,25))
        nn.init.zeros_(self.trunk[-1].weight)
        nn.init.zeros_(self.trunk[-1].bias)

    def forward(self,x):
        z=self.trunk(x)
        d=z[:,:24].view(-1,12,2).tanh()
        return torch.stack([d[:,:,0]*3.6,d[:,:,1]*1.4],2),z[:,24]


class LinkHead(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,x):
        return self.net(x)[:,0]
