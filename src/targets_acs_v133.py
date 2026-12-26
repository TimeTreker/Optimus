"""Training and offline evaluation labels. No future signals passed to Metis.update."""
from functools import lru_cache
from pathlib import Path
import math
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from acs_v12_labels import CELLS,table,flow_proxy
from acs_v113_loss import verified
from acs_native_stream import relative,H,W,N,RIG
from delay_acs_v132 import DelayStream,corrected,loss_for as base_loss
from metis_memory_v133 import Z,BANDS
from prepare_acs_v133 import DEST

HORIZONS=(1,2,3,4)
EXTRA=dict(voxel=.14,movable=.045,motion=.04,speed=.015,certainty=.015,
           forecast=.10,direction=.035,link=.025,elements=.075)
GRID=np.stack(np.meshgrid(np.arange(64),np.arange(56),indexing='ij'),-1).reshape(-1,2)
ANCHOR=(GRID+.5)*[36/64,32/56]-[8,16]


def aligned_state(state,pose):
    x,y,a=pose
    c,s=math.cos(a),math.sin(a)
    k=np.flatnonzero((state==1)|(state==2))
    xy=CELLS[k]@np.array([[c,s],[-s,c]])+(x,y)
    ij=np.floor((xy+20)/.4).astype(int)
    ok=((ij>=0)&(ij<[H,W])).all(1)
    out=np.zeros(N,'u1')
    np.maximum.at(out,ij[ok,0]*W+ij[ok,1],state[k[ok]])
    return out


def elements(clip,i):
    sup=clip.supervision
    exp=sup.expert
    row=sup.ix[i]
    c=table(exp,'cells')[row]
    p=table(exp,'points')[row]
    r,t=sup.transform[i,0,:2],sup.transform[i,0,2]
    result=np.zeros((H,W,4),'u1')
    for ch,(kind,n) in enumerate(((4,6),(1,2),(0,1),(2,8))):
        if kind==1 and not exp:
            # Dedicated visible stop paint targets on the scale set.
            ids=table(False,'paint_cells')[row]
            points=table(False,'paint_points')[row]
        else:
            ids,points=c[kind],p[kind]
        if not (ids>=0).any():continue
        good=ids>=0
        xy=(ANCHOR[ids[good],None,:]+points[good,:n].astype('f4')*8.)@r+t
        image=np.zeros((H,W),'u1')
        for line in np.floor((xy+20)/.4).astype('i4'):
            uv=np.ascontiguousarray(line[:,::-1])
            if n==1:cv2.circle(image,tuple(uv[0]),1,1,-1)
            elif n==8:cv2.fillPoly(image,[uv],1)
            else:cv2.polylines(image,[uv],False,1,1)
        result[:,:,ch]=image
    return result.reshape(N,4)


def graph(clip,i,centers):
    sup=clip.supervision
    known,edges=table(sup.expert,'lane_links')[sup.ix[i],:,:len(centers),:len(centers)]
    # The cached first matrix is the supervision mask. Only the second one
    # contains directed successors. No road-level SD edges are used as truth.
    seg=centers[:,1:]-centers[:,:-1]
    axis=(np.rint(np.arctan2(seg[...,1],seg[...,0])*4/np.pi).astype(int)%8)
    k=np.floor((centers+20)/.4).astype(int)
    valid=((k>=0)&(k<[H,W])).all(-1)
    ids=k[...,0]*W+k[...,1]
    target=np.zeros((N,2),'u1')
    use=valid[:,:-1]&(np.linalg.norm(seg,axis=-1)>1e-4)
    np.bitwise_or.at(target[:,0],ids[:,:-1][use],(1<<axis[use]).astype('u1'))
    a,b=np.where(known&edges&valid[:,-1,None])
    np.bitwise_or.at(target[:,1],ids[a,-1],(1<<axis[b,0]).astype('u1'))
    return target


def depth_truth(y,reference):
    b=len(reference)
    # Only actual return endpoints and measured ray interiors are scored.
    out=np.zeros((b*N,BANDS),'u1')
    idx=y['indices'].numpy()
    pts=y['points'].numpy()
    assert ((idx//N)%7==0).all()
    frame=idx//(7*N)
    k=frame*N+idx%N
    z=pts[:,2]*3
    layer=np.searchsorted(Z,z)
    xy=pts[:,:2]*[60.,20.]
    origin=np.asarray(RIG['lidar']['mount']['xyz_m'])
    for fraction in (.35,.60,.82):
        # Use the measured ray only for sparse free-space supervision.
        pos=origin[:2]*[1,-1]*(1-fraction)+xy*fraction
        ij=np.floor((pos+20)/.4).astype(int)
        valid=((ij>=0)&(ij<[H,W])).all(1)
        cell=frame*N+ij[:,0]*W+ij[:,1]
        bins=np.searchsorted(Z,origin[2]*(1-fraction)+z*fraction)
        out[cell[valid],bins[valid]]=1
    state=reference.ravel()[k]
    ok=(state==1)|(state==2)
    np.maximum.at(out,(k[ok],layer[ok]),state[ok])
    return out.reshape(b,N,BANDS)


class Supervision:
    def __init__(self,clip):
        self.clip=clip
        self.rows=verified(clip.e['tag'],clip.e['sha'])
        clip.supervision.future.fill(-1)
        with np.load(DEST/(clip.e['tag']+'.npz'),allow_pickle=False) as z:
            assert z['sha'].item()==clip.e['sha']
            self.offsets,self.semantic=z['offsets'],z['samples']
        self.state=lru_cache(76)(self.get)

    def get(self,k):
        y=self.clip.supervision.project(k,k,0)[0]
        return corrected(y,self.rows[k])

    def future(self,i,h):
        c=self.clip
        target=c.times[i]+int(h*1000000)
        k=np.searchsorted(c.times,target)
        k=min(len(c.times)-1,int(k))
        if k and abs(c.times[k-1]-target)<abs(c.times[k]-target):k-=1
        if (abs(c.times[k]-target)>50000 or not self.rows[k]['valid'] or
              any(j in c.resets for j in range(i+1,k+1))):
            return np.zeros(N,'u1')
        return aligned_state(self.state(k),relative(c.steps[i].pose,c.steps[k].pose))

    def add(self,a,b,y):
        c=self.clip
        size=b-a
        sem=np.zeros((size,N),'u1')
        forecast=np.zeros((size,N,len(HORIZONS)),'u1')
        topology=np.zeros((size,N,2),'u1')
        traffic=np.zeros((size,N,4),'u1')
        flow=np.zeros((size,N,4),'f4')
        reference=np.zeros((size,N),'u1')
        for j,i in enumerate(range(a,b)):
            if not self.rows[i]['valid']:continue
            s,t=self.offsets[i:i+2]
            cells,types=self.semantic[s:t].T
            sem[j,cells]=types
            for k,h in enumerate(HORIZONS):forecast[j,:,k]=self.future(i,h)
            now=corrected(y['state'][j,0].numpy(),self.rows[i])
            reference[j]=now
            flow[j]=flow_proxy(now,self.future(i,.5),.5)
            lanes=y['centers'][j,y['mask'][j]].numpy()
            if len(lanes):topology[j]=graph(c,i,lanes)
            traffic[j]=elements(c,i)
        y.update({k:torch.from_numpy(v) for k,v in dict(semantic=sem,forecast=forecast,
                   topology=topology,elements=traffic,voxel=depth_truth(y,reference),flow=flow,reference=reference).items()})
        return y


class Training(DelayStream):
    def __init__(self,e,epoch):
        super().__init__(e,epoch)
        self.extra=Supervision(self)

    def training_window(self,a,b):
        raw,_,_,_,y=super().training_window(a,b)
        self.extra.add(a,b,y)
        # Large, unused legacy targets do not need to travel to CUDA.
        for k in ('points','indices','links','centers','slot','mask'):y.pop(k)
        return raw,None,None,None,y


def loss_for(e,raw,out,y):
    loss,terms,counts=base_loss(e,raw,out,y)
    device=out['occ'].device
    get=lambda k:y[k].to(device,non_blocking=True)
    valid=(get('valid')[:,0]&out['available'])[:,None]
    core=valid&get('maps')[:,:,0].bool()
    def avg(x,w):
        return (x*w).sum()/w.sum().clamp_min(1.)
    def binary(k,t,mask,boost):
        cost=F.binary_cross_entropy_with_logits(out[k].float(),t.float(),reduction='none')
        return avg(cost,mask.float()*(1+boost*t.float()))
    v=get('voxel')
    sem=get('semantic')
    flow=get('flow')
    now=get('reference')
    moving=flow[...,1]>0
    use=core&(flow[...,0]>0)
    future=get('forecast')
    g=get('topology').long()
    angles=torch.arange(8,device=device)
    direction=(g[:,:,0,None]>>angles)&1
    links=(g[:,:,1,None]>>angles)&1
    elements=get('elements')
    extra=dict(
        voxel=binary('voxel',v==2,(v>0)&valid[...,None],10),
        movable=binary('movable',sem==2,(sem>0)&valid,5),
        motion=binary('moving',moving,use,4),
        speed=avg(F.smooth_l1_loss(out['velocity'],flow[...,2:],reduction='none').mean(-1),use*(1.+4*moving)),
        certainty=binary('trust',use,core&(now==2),1),
        forecast=binary('future',future==2,(future>0)&valid[...,None],6),
        direction=binary('direction',direction,core[...,None],80),
        link=binary('links',links,core[...,None],160),
        elements=binary('elements',elements,core[...,None],40))
    terms.update(extra)
    tags=torch.stack([(use&moving).sum(),use.sum(),((sem==2)&valid).sum(),
                      ((future>0)&valid[...,None]).sum(),(elements.bool()&core[...,None]).sum()])
    counts.update(dict(zip(('moving','motion','movable','future','elements'),map(int,tags.tolist()))))
    return loss+sum(EXTRA[k]*v for k,v in extra.items()),terms,counts
