"""Ego-local translation likelihood. No route, absolute position, segment ID or label enters the net."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from scipy import ndimage
from scipy.fft import rfft2,irfft2
from sd_local_map import RoadGuard,SDMemory,RoadMap

RADIUS=6
HALO=3
WINDOW=RADIUS+HALO
EXTENT=WINDOW+5
MARGIN=22
CHANNELS=14
PAD=2*EXTENT+2
SHAPE=(72+2*PAD,64+2*PAD)
AX=np.arange(-RADIUS,RADIUS+1,dtype=np.float32)
XY=np.stack(np.meshgrid(AX,AX,indexing='ij'),-1)
AT=np.arange(-EXTENT,EXTENT+1)*2
X,Y=np.meshgrid(np.arange(72)*.5-7.75,np.arange(64)*.5-15.75,indexing='ij')
NEAR=np.exp(-((X-4)**2/80+Y**2/42)).astype('f4')
EGO=np.exp(-((X-1)**2/22+Y**2/5)).astype('f4')

def rotation(compass):
    yaw=compass-np.pi/2
    c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s],[s,c]],'f4')

def draw(pairs,weights,shape,pad):
    """Bilinear splat of weighted directed segments. Pitch 0.5 metres."""
    out=np.zeros((6,*shape),'f4')
    if not len(pairs):return out
    p=np.asarray(pairs,'f4').reshape(-1,2,2)
    v=p[:,1]-p[:,0]
    length=np.linalg.norm(v,axis=1)
    u=v/np.maximum(length[:,None],.0001)
    n=np.maximum(1,np.ceil(length*3).astype(int))
    ids=np.repeat(np.arange(len(n)),n)
    s=(np.arange(len(ids))-np.repeat(np.cumsum(n)-n,n)+.5)/n[ids]
    xy=(p[ids,0]+v[ids]*s[:,None]+[8,16])*2+pad-.5
    a,b=np.floor(xy).astype(int).T
    fx,fy=xy.T-[a,b]
    x,y=u.T
    w=weights[:,0]*length/n
    z=np.stack((w,w*x,w*y,w*(x*x-y*y),w*2*x*y,w*weights[:,1]),0)[:,ids]
    for i,wi in ((a,1-fx),(a+1,fx)):
        for j,wj in ((b,1-fy),(b+1,fy)):
            keep=(i>=0)&(j>=0)&(i<shape[0])&(j<shape[1])
            np.add.at(out,(slice(None),i[keep],j[keep]),(z*(wi*wj))[:,keep])
    return out

def sensor_spectrum(evidence,graph):
    """One frozen, SD-independent observation shared across all position hypotheses."""
    free,occ,outer,road=ndimage.zoom(evidence[1:].astype('f4'),(1,72/64,1),order=1,grid_mode=True,mode='nearest')
    lanes=[l for l in graph['lanes'] if l['confidence']>=.55]
    fields=np.zeros((6,72,64),'f4')
    if lanes:
        points=np.array([l['center'] for l in lanes],'f4')
        pairs=np.stack((points[:,:-1],points[:,1:]),2)
        weights=np.repeat(np.array([[l['confidence'],0.] for l in lanes],'f4'),points.shape[1]-1,axis=0)
        fields=ndimage.gaussian_filter(draw(pairs,weights,(72,64),0),(0,1.5,1.5))*5.
    center,dx,dy,cos2,sin2,_=fields/np.maximum(1,fields[:1])
    rgb=np.stack([road,free,outer,NEAR*road,NEAR*free,NEAR*outer,center,dx,dy,
                  cos2,sin2,center,road,EGO]).astype('f4')
    return rfft2(np.pad(rgb,((0,0),(PAD,PAD),(PAD,PAD))))

def surface(spectrum,roads):
    """Cross-correlate over translations only. Padding prevents wrap-around inside the search."""
    if not roads:return np.zeros((CHANNELS,len(AT),len(AT)),'f4')
    z=draw([r['points'] for r in roads],np.array([[1.,float(r['junction'])] for r in roads],'f4'),SHAPE,PAD)
    use=[0,0,0,0,0,0,0,1,2,3,4,5,5,0]
    corr=irfft2(spectrum*rfft2(z).conj()[use],s=SHAPE)
    corr=corr[:,AT[:,None],AT[None,:]]
    return corr/np.array([90,50,25,15,10,5,30,20,20,20,20,25,50,4],'f4')[:,None,None]

class AlignmentNet(nn.Module):
    """Valid convolutions prevent border padding from indicating the desired offset."""
    def __init__(self):
        super().__init__()
        self.score=nn.Sequential(nn.Conv2d(CHANNELS,24,3),nn.SiLU(),nn.Conv2d(24,24,3),
                                 nn.SiLU(),nn.Conv2d(24,16,3),nn.SiLU(),nn.Conv2d(16,1,1))
    def forward(self,t):
        return self.score(t).squeeze(1)

def transform(roads,delta):
    """Undo the measured displacement only in the local SD layer. No ego-pose writes."""
    if not roads:return []
    p=np.array([r['points'] for r in roads])+delta
    keep=((p.max(1)>[-9,-17])&(p.min(1)<[29,17])).all(1)
    valid={r['id'] for r,k in zip(roads,keep) if k}
    return [dict(r,points=q.tolist(),successors=[j for j in r['successors'] if j in valid])
            for r,q,k in zip(roads,p,keep) if k]

@dataclass
class Estimate:
    shift:np.ndarray
    confidence:float
    spread:float
    decision:str
    def serialize(self):
        return dict(shift=self.shift.tolist(),trust=self.confidence,spread=self.spread,decision=self.decision)

class OffsetFilter:
    def __init__(self):
        self.last=None
    def clear(self):
        self.last=None
    def estimate(self,logits,step):
        dt,dx,dy,yaw=map(float,step)
        if not np.isfinite(step).all() or dt<=0 or dt>.35 or abs(yaw)>.6 or np.hypot(dx,dy)>4:
            self.clear()
        if logits is None or not np.isfinite(logits).all() or np.ptp(logits)<.01:
            self.clear()
            return Estimate(np.zeros(2),0.,0.,'off')
        # Forget old likelihoods, transform their displacement into today's ego axes.
        z=np.clip(logits-logits.max(),-12,0)
        if self.last is not None:
            c,s=np.cos(yaw),np.sin(yaw)
            q=XY@np.array([[c,s],[-s,c]])+RADIUS
            prev=ndimage.map_coordinates(self.last,q.transpose(2,0,1),order=1,cval=-8.)
            z=.30*z+.70*prev
        self.last=z-z.max()
        # Broad prior for drift. No map ground truth, scenario type or injected bias available.
        logp=self.last-.5*np.sum(XY**2,axis=-1)/(4.5**2)
        p=np.exp(logp-logp.max());p/=p.sum()
        mean=(p[...,None]*XY).sum((0,1))
        spread=float(np.sqrt(np.sum(p*np.sum((XY-mean)**2,axis=-1))))
        origin=float(p[RADIUS,RADIUS]/p.max())
        # Keep clean navigation still. Ambiguous parallel carriageways are downweighted.
        if origin>=.62 or np.linalg.norm(mean)<.70:
            delta=np.zeros(2)
        else:
            delta=mean*np.clip((.70-origin)/.55,0.,1.)
        trust=float(np.clip((3.6-spread)/1.55,0.,1.))
        if np.linalg.norm(delta)>6.7 or trust<.12:return Estimate(np.zeros(2),0.,spread,'off')
        return Estimate(delta,trust,spread,'move' if np.linalg.norm(delta)>.05 else 'keep')

class RegisteredMemory(SDMemory):
    """Plug-in replacement for SDMemory. Use a margin of MARGIN metres for the incoming map."""
    def __init__(self,cuts,aligner):
        super().__init__(cuts)
        self.aligner=aligner.eval().requires_grad_(False)
        self.registration=OffsetFilter()
        self.estimate=None

    def guarded(self,prior,step,roads,evidence,graph,logits):
        result=self.registration.estimate(logits if roads else None,step)
        self.estimate=result
        active=transform(roads,result.shift) if result.confidence else []
        local=self.guard.read(prior,active,evidence,graph)
        # Only lower trust. No evidence can bring a rejected segment back in this frame.
        for r in local.roads:r['trust']*=result.confidence
        return local

    @torch.no_grad()
    def read(self,step,roads,evidence,graph):
        prior=self.tracks.read(step)
        logits=None
        if roads:
            with torch.autocast(device_type='cpu',enabled=False):
                v=surface(sensor_spectrum(evidence,graph),roads)
                t=v[:,5:-5,5:-5]
                logits=self.aligner(torch.from_numpy(t[None]))[0].numpy()
        return self.guarded(prior,step,roads,evidence,graph,logits)
