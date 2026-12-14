"""Classical local scan matching. No tensor runtime, learned parameters or ground truth."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates

MARGIN=8.
RESET_M=4.
R=6
XX,YY=np.meshgrid(np.arange(-R,R+1),np.arange(-R,R+1),indexing='ij')
DELTA=np.stack([XX*1.125,YY],2).astype('f4')
PITCH=np.array([36/64,32/64],dtype='f4')
PAD=4*R+1
SIZE=64+2*PAD
INDEX=((XX*SIZE+YY)*2).reshape(-1,1)
X,Y=np.meshgrid((np.arange(64)+.5)*PITCH[0]-8,(np.arange(64)+.5)*PITCH[1]-16,indexing='ij')
RADIAL=(.4+.6*np.exp(-((X-4)**2/155+Y**2/85))).astype('f4')
VEHICLE=np.exp(-((X-1)**2/35+Y**2/7)).astype('f4')
def rotation(compass):
    yaw=compass-np.pi/2
    c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s],[s,c]])

@dataclass
class Estimate:
    shift:np.ndarray
    confidence:float
    spread:float
    decision:str
    def serialize(self):
        return dict(shift=self.shift.tolist(),trust=float(self.confidence),spread=float(self.spread),decision=self.decision)

def observed_fields(evidence,graph,*,validate=False):
    # Directed centerline support. Gaussian smoothing accounts for coarse SD quantization.
    density=np.zeros((3,64,64),'f4')
    if graph['lanes']:
        p=np.asarray([v['center'] for v in graph['lanes']],'f4')
        u=np.diff(p,axis=1)
        d=np.linalg.norm(u,axis=2)
        conf=np.asarray([v['confidence'] for v in graph['lanes']],'f4')[:,None]
        q=np.floor(((p[:,1:]+p[:,:-1])*.5+[8,16])/PITCH).astype(int)
        ok=((q>=0)&(q<64)).all(2)
        i,j=q[ok].T
        z=np.concatenate([d[:,:,None],u],2)*conf[:,:,None]
        np.add.at(density,(slice(None),i,j),z[ok].T)
        density=gaussian_filter(density,(0,2.,2.))*9.
        density/=np.maximum(1,density[:1])
    unknown,free,occupied,outside,road=evidence.astype('f4',copy=False)
    weight=RADIAL*(1.-occupied)*(1.-.65*unknown)
    center,dx,dy=density
    base=(.95*(road-.5)+.34*(free-outside))*weight+.14*center+.15*VEHICLE
    maps=[base,dx*.19,dy*.19,weight]
    if validate:
        # A second check uses unsigned road support. Turning a directed arrow around on an
        # unchanged road must not by itself translate the GNSS position to the opposite lane.
        surface=np.clip(.8*road+.2*(free+.5*(unknown+occupied)),0.,1.)
        if np.ptp(road)<.01 and free.max()<.01:surface=center
        maps.append(surface)
    return np.pad(np.stack(maps),((0,0),(PAD,PAD),(PAD,PAD))).reshape(len(maps),-1)

def match_scores(field,roads,*,validate=False):
    """Evaluate all 13x13 translations by reading the same cached 0.5 m raster."""
    p=np.array([r['points'] for r in roads],'f4')
    if not len(p):return None
    v=p[:,1]-p[:,0]
    length=np.linalg.norm(v,axis=1)
    n=np.ceil(length/1.5).astype(int).clip(1,20)
    ids=np.repeat(np.arange(len(n)),n)
    f=(np.arange(len(ids))-np.repeat(np.cumsum(n)-n,n)+.5)/n[ids]
    ij=np.floor((p[ids,0]+v[ids]*f[:,None]+[8,16])/PITCH).astype(int)
    ok=((ij>=-2*R)&(ij<64+2*R)).all(1)
    if ok.sum()<5:return None
    i,j=ij[ok].T+PAD
    u=(v/np.maximum(length[:,None],1e-4))[ids[ok]]
    indices=INDEX+i*SIZE+j
    costs=field[0,indices]+field[1,indices]*u[:,0]+field[2,indices]*u[:,1]
    w=field[3,indices].sum(1)
    if w.max()<2:return None
    score=costs.sum(1)/(w+8.)
    if validate:
        return score.reshape(13,13),field,indices,ids[ok]
    return score.reshape(13,13)

class OffsetFilter:
    def __init__(self):self.clear()
    def clear(self):
        self.last=None
        self.age=0.
        self.correction=np.zeros(2)
        self.quality=0.
        self.pending=None
        self.count=0
    def estimate(self,scores,step,*,hold=False):
        dt,dx,dy,yaw=map(float,step)
        if not np.isfinite(step).all() or dt<=0 or dt>.35 or abs(yaw)>.6 or np.hypot(dx,dy)>4:
            self.clear()
        c,s=np.cos(yaw),np.sin(yaw)
        if scores is None or not np.isfinite(scores).all() or np.ptp(scores)<.03:
            if hold and self.quality>0 and self.age+dt<=1.001:
                self.age+=dt
                self.correction=self.correction@np.array([[c,-s],[s,c]])
                self.last=None
                return Estimate(self.correction.copy(),self.quality*np.exp(-2*self.age),0.,'hold')
            self.clear()
            return Estimate(np.zeros(2),0.,0.,'off')
        if self.last is not None:
            q=(DELTA@np.array([[c,s],[-s,c]]))/[1.125,1.]+R
            prev=map_coordinates(self.last,q.transpose(2,0,1),order=1,mode='nearest')
            alpha=np.clip(1-np.exp(-dt/.26),.2,1.)
            scores=alpha*scores+(1-alpha)*prev
        self.last=scores
        self.age=0.
        benefit=scores.max()-scores[R,R]
        z=(scores-scores.max())/.035-.5*np.sum(DELTA**2,axis=2)/4.5**2
        p=np.exp(z-z.max());p/=p.sum()
        shift=(p[:,:,None]*DELTA).sum((0,1))
        spread=float(np.sqrt(np.sum(p*np.sum((DELTA-shift)**2,axis=2))))
        quality=float(np.clip((4.25-spread)/2.5,0,1)*np.clip(benefit/.12,0,1))
        if benefit<.12 or quality<.19 or np.linalg.norm(shift)<1.15 or scores.max()<.21:
            self.count=0
            self.pending=None
            self.correction=np.zeros(2);self.quality=0.
            return Estimate(np.zeros(2),0.,spread,'keep')
        # Isolated best matches are insufficient, particularly with an outdated branch.
        rot=np.array([[c,-s],[s,c]])
        if self.pending is None or np.linalg.norm(self.pending@rot-shift)>1.35:
            self.count=1
            self.pending=shift
        else:
            self.count+=1
            self.pending=.55*(self.pending@rot)+.45*shift
        if self.count<3:
            self.correction=np.zeros(2);self.quality=0.
            return Estimate(np.zeros(2),0.,spread,'keep')
        self.correction=self.pending*np.clip((benefit-.09)/.11,.3,1.)
        self.quality=quality
        return Estimate(self.correction.copy(),quality,spread,'move')

class ConsensusFilter(OffsetFilter):
    """Keep translation and bearing checks separate. A single unmatched branch has limited influence."""
    def clear(self):
        super().clear()
        self.confirmed=None
        self.elapsed=0.
        self.strength=0.
    def fallback(self,est):
        # Short, decaying dead-reckoned carry between reliable matches, never a new vote.
        if self.confirmed is None or self.elapsed>1.2:return est
        return Estimate(self.confirmed.copy(),self.strength*np.exp(-2*self.elapsed),est.spread,'hold')
    def estimate(self,match,step,*,hold=False):
        self.reason='insufficient'
        self.check=None
        if self.confirmed is not None:
            self.elapsed+=float(step[0])
            c,s=np.cos(step[3]),np.sin(step[3])
            self.confirmed=self.confirmed@np.array([[c,-s],[s,c]])
        if match is None:
            self.pending=None;self.count=0;self.last=None
            if not hold or not 0<step[0]<=.35 or abs(step[3])>.6 or np.hypot(*step[1:3])>4:self.clear()
            if self.elapsed>1.:self.clear()
            return self.fallback(Estimate(np.zeros(2),0.,0.,'off'))
        scores,field,indices,ids=match
        est=super().estimate(scores,step,hold=hold)
        if est.decision!='move':return self.fallback(est)
        # Compare the same visible SD samples before and after the proposal.
        raw=indices[len(indices)//2]
        best=indices[int(np.argmin(np.sum((DELTA-est.shift)**2,axis=2)))]
        both=np.minimum(field[3,raw],field[3,best])
        w=both.sum()
        p,q=field[4,raw],field[4,best]
        initial=float(np.dot(p,both)/max(w,.001));final=float(np.dot(q,both)/max(w,.001))
        gain=np.bincount(ids,weights=both*(q-p))
        # Remove the strongest single contributor, then require residual support.
        other=float((gain.sum()-gain.max())/max(w,.001))
        self.check=(initial,final,other,float(w))
        if w<2.5:reason='visibility'
        elif final-initial<.055 or initial>.86:reason='surface'
        elif final<.58:reason='inconsistent'
        elif other<.012 and initial>.38:reason='single'
        else:
            self.reason='supported'
            self.strength=est.confidence
            self.elapsed=0.
            self.confirmed=est.shift.copy()
            return est
        self.reason=reason
        self.quality=0.
        self.correction=np.zeros(2)
        return self.fallback(Estimate(np.zeros(2),0.,est.spread,'keep'))
