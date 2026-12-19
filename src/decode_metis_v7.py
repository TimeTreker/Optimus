"""Causal map correction and local one-to-one identity tracking. No reference inputs."""
from dataclasses import dataclass
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from decode_metis_v6 import Output, LocalIDs, geometry
from metis_v2 import normalize, relative
from refit_topology_v11 import align
from metis_map_v4 import axes
from metis_map_v5 import LOW,HIGH
from metis_map_v7 import features, MemoryHead, LinkHead
from train_metis_v7 import ROOT,read,digest


def restore(epoch):
    info=read(ROOT/'trained.json')
    path=ROOT/f'epoch-{epoch}.pt'
    assert info['curves'][epoch-1]['sha']==digest(path)
    weights=torch.load(path,map_location='cpu',weights_only=True)
    models=MemoryHead(info['dims'][0]),LinkHead(info['dims'][1])
    for net,k in zip(models,('geo','link')):
        net.load_state_dict(weights[k])
        net.eval().requires_grad_(False)
    return models


@dataclass
class Estimate:
    shift: np.ndarray
    trust: np.ndarray
    probability: np.ndarray
    votes: np.ndarray
    supported: np.ndarray


@torch.inference_mode()
def predict(data,pose,nets):
    x,p,r,w=features(data,pose)
    node,edge=nets
    z,s=node(torch.from_numpy(x))
    move=z.numpy()@axes(data['q']).transpose(0,2,1)
    links=edge(torch.from_numpy(r)).sigmoid().numpy()
    # No unsupported geometry change. Edges are evaluated on the same directed candidates.
    move[w==0]=0.
    return move,s.sigmoid().numpy(),p,links,r[:,3]*4,w>0


def estimates(data,prediction):
    off=data['offsets']
    move,conf,pairs,score,support,seen=prediction
    cuts=np.searchsorted(pairs[:,0],off)
    for k,(start,end) in enumerate(zip(off[:-1],off[1:])):
        sl=slice(cuts[k],cuts[k+1])
        a,b=pairs[sl,:2].T-start
        p=np.zeros((end-start,end-start),'f4')
        v=np.zeros_like(p)
        p[a,b]=score[sl]
        v[a,b]=support[sl]
        yield Estimate(move[start:end],conf[start:end],p,v,seen[start:end])


def correct(view,pred,config):
    gain,threshold,votes=config[:3]
    gate=config[3] if len(config)>3 else 0.
    if not gain and threshold>=1.:
        return view
    # Calibrate only uncertain tracks, or only higher-confidence tracks for a negative gate.
    use=(pred.trust<=gate if gate>0 else pred.trust>=-gate)
    q=view.q if not gain else np.where(use[:,None,None],(view.q+gain*pred.shift).clip(LOW,HIGH),view.q)
    adj=view.links.copy()
    mem=view.memory.copy()
    if threshold<1.:
        gap,cos=geometry(q)
        possible=((pred.probability>=threshold)&(pred.votes>=votes)&(gap<1.65)&(cos>.35)
                  &~adj&~adj.T&~np.eye(len(q),dtype=bool))
        # Directed additions must be supported by geometry. Require both tracks to be
        # seen in the temporal bank or a very tight physical join of two current lines.
        seen=pred.supported[:,None]&pred.supported[None,:]
        possible &= seen | ((gap<.65)&(cos>.85)&(view.age[:,None]==0)&(view.age[None,:]==0))
        possible &= ~possible.T|(pred.probability>pred.probability.T)
        adj |= possible
        mem |= possible&((pred.votes>0)|(view.age[:,None]>.001)|(view.age[None,:]>.001))
    return Output(q,adj,view.sources,mem,view.origin,view.age)


class Tracks:
    """Associate original V6 curves independently of output refinements. No ID inheritance on gaps."""
    def __init__(self,mode):
        self.mode=mode
        self.base=LocalIDs(.45)
        self.previous=None
        self.next_id=0

    def publish(self,view,pose):
        q=view.q
        if self.mode=='base':
            return self.base.publish(q,pose)
        ids=np.full(len(q),-1,'i8')
        hits=np.ones(len(q),'f4')
        flags=np.column_stack((view.links.any(0),view.links.any(1))).astype('f4')
        if self.previous is not None:
            old,stamp,prev,age,roles=self.previous
            if .001<pose[0]-stamp[0]<=.35 and len(q) and len(old):
                moved=align(old,relative(stamp,pose))
                diff=moved[:,None]-q
                d=np.linalg.norm(diff,axis=-1)
                direction=normalize(q[:,-1]-q[:,0])
                cos=normalize(moved[:,-1]-moved[:,0])@direction.T
                # A moving window changes the start/end more than the perpendicular error.
                side=np.abs(diff[:,:,:,0]*direction[None,:,None,1]-diff[:,:,:,1]*direction[None,:,None,0]).mean(2)
                mean=d.mean(2)
                ends=d[:,:,[0,-1]].max(2)
                changed=np.abs(flags-roles[:,None]).sum(2)
                strict=self.mode=='tight'
                gate=1.65 if strict else 2.5
                valid=(cos>.85)&(mean<gate)&(side<1.25)&(ends<gate*2.4)
                cost=.76*mean+.35*side+.055*ends+.65*(1.-cos)
                if self.mode!='wide':
                    cost+=.10*changed-.035*np.minimum(5,age[:,None])
                i,j=linear_sum_assignment(np.where(valid,-np.exp(-cost/.46),0.))
                ok=valid[i,j]
                a,b=i[ok],j[ok]
                ids[b]=prev[a]
                hits[b]=age[a]+1.
        fresh=ids<0
        ids[fresh]=self.next_id+np.arange(fresh.sum())
        self.next_id+=int(fresh.sum())
        self.previous=q,pose,ids,hits,flags
        return ids
