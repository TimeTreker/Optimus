"""V1.12 sparse road obstacle residual. Only delivered LiDAR and ego odometry enter this module."""
import numpy as np
import cv2
import torch
from torch import nn
from acs_native_stream import relative
from acs_v110_evidence import current_scan,aligned

N=20000
XY=(np.indices((200,100)).reshape(2,-1).T+.5)*.4-20.
D=12


def area_sum(x,n):
    return cv2.boxFilter(x.reshape(200,100),-1,(n,n),normalize=False,borderType=cv2.BORDER_CONSTANT).ravel()


def geometry(xyz):
    # Native cell support. Fit a local plane to a trimmed lower envelope in
    # a square ring with the central 3x3 cells removed, including behind ego.
    rc=np.floor((xyz[:,:2]+20.)/.4).astype(int)
    ok=((rc>=0)&(rc<[200,100])).all(1)
    rc=rc[ok]
    i=rc[:,0]*100+rc[:,1]
    z=xyz[ok,2]
    n=np.bincount(i,minlength=N)
    lo=np.full(N,np.inf)
    hi=np.full(N,-np.inf)
    np.minimum.at(lo,i,z)
    np.maximum.at(hi,i,z)
    k=np.flatnonzero(n)
    low=np.where(n,lo,0.)
    def ring(v):return area_sum(v,13)-area_sum(v,3)
    mask=((n>0)&(abs(low)<2.)).astype(float)
    mean=ring(mask*low)/np.maximum(1.,ring(mask))
    mask*=abs(low-mean)<.20
    u,v=XY.T
    norm=ring(mask)[k]
    def avg(t):return ring(t*mask)[k]/np.maximum(norm,1)
    x,y,g=map(avg,(u,v,low))
    xx,yy,xy=avg(u*u)-x*x,avg(v*v)-y*y,avg(u*v)-x*y
    xz,yz=avg(u*low)-x*g,avg(v*low)-y*g
    det=xx*yy-xy*xy
    a,b=(xz*yy-yz*xy)/np.maximum(.1,det),(yz*xx-xz*xy)/np.maximum(.1,det)
    sigma=np.sqrt(np.maximum(0,avg(low**2)-g*g-a*xz-b*yz))
    residual=hi[k]-g-a*(u[k]-x)-b*(v[k]-y)
    spread=hi[k]-lo[k]
    slope=np.hypot(a,b)
    confidence=(norm>=7)&(det>.08)&(slope<.30)&(sigma<.14)
    h=np.where(confidence,residual,spread)
    values=np.zeros(N)
    values[k]=((h>=.16)&(h<=2.9))*np.minimum(n[k],3)
    close=area_sum(values,5)[k]
    extent=area_sum((values>0).astype(float),5)[k]
    features=np.column_stack([h,spread,residual,sigma,slope,norm/32.,np.log1p(n[k]),close/5.,
                               extent/5.,np.minimum(det,4),np.hypot(x-u[k],y-v[k]),confidence])
    # Promotion only with several raised returns. A weak or missing
    # plane cannot promote a flat patch on the strength of a single return.
    eligible=(h>=.16)&(h<=2.9)&(close>=2)&(confidence|(spread>=.23))
    return k,features.clip(-3,4).astype('f4'),eligible


def delivered(f,points):
    e=current_scan(f)
    if e is None:return None
    xy,_,keep=aligned(points,f,e)
    return np.column_stack([xy[keep].numpy(),points[keep,2].numpy()*3.]).astype('f8')


class LowHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(D,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
        self.register_buffer('scale',torch.tensor([4.,3.,3.,10.,4.,1.,1.,1.,1.,1.,1.,1.]))
    def forward(self,x):
        return self.net(x*self.scale).flatten()


def load_low(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    net=LowHead()
    net.load_state_dict(ck['model'])
    return net.eval()


@torch.no_grad()
def detect(net,xyz):
    k,x,ok=geometry(xyz)
    score=net(torch.from_numpy(x[ok])).sigmoid().numpy()
    return k[ok][score>=.65]


def zone(road):
    return cv2.dilate(road.reshape(200,100).astype('u1'),np.ones((3,3),'u1')).ravel()>0


def promote(state,support,road):
    ids=support[zone(road)[support]&(state[support]!=2)]
    out=state.copy()
    out[ids]=2
    return out,ids
