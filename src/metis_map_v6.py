"""V6 causal submap. Inputs are V5 outputs and relative odometry only."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from metis_v2 import relative, normalize
from refit_topology_v11 import align
from metis_map_v4 import axes
from metis_map_v5 import LOW, HIGH, relations, JunctionNet
from decode_metis_v2 import associations


@dataclass
class Snapshot:
    q: np.ndarray
    links: np.ndarray
    direct: np.ndarray
    pose: np.ndarray
    count: int
    conf: np.ndarray
    seen: np.ndarray
    streak: np.ndarray
    votes: np.ndarray
    past: np.ndarray
    diff: np.ndarray


def snapshot(v5, obs, previous):
    views = v5.observe(obs)[0]
    q, links = views['full']
    direct, edges = views['topology']
    _, _, pose, trust, seen = v5.temporal.past
    n = len(direct)
    streak = np.zeros(len(q),'f4')
    streak[:n] = 1.
    votes = np.zeros(links.shape,'f4')
    votes[:n,:n] = edges
    past, diff = np.zeros_like(q), np.zeros_like(q)
    diff[:n] = direct-q[:n]
    if previous is not None and .001 < pose[0]-previous.pose[0] <= .35:
        motion = relative(previous.pose,pose)
        a,b = associations(previous.q, q, motion, 1.6)
        past[b] = align(previous.q[a],motion)-q[b]
        streak[b] += previous.streak[a]
        votes[np.ix_(b,b)] += previous.votes[np.ix_(a,a)]*.86
    return Snapshot(q,links,edges,pose,n,trust,seen,streak,votes,past,diff)


def margins(x):
    e = x[:,[0,-1]]
    return np.concatenate([e-LOW,HIGH-e],2)


def transport(s, pose):
    """Re-intersect moving borders in the outward tangent frame. Never write this to memory."""
    motion = relative(s.pose,pose)
    r = align(s.q,motion)
    out = r.copy()
    drive = np.linalg.norm(motion[:2])
    if drive > .03:
        mask = margins(s.q)
        grid = np.linspace(0,1,12,dtype='f4')[None,:,None]
        for i,k,step,weight in ((0,0,1,1.-grid),(1,-1,-1,grid)):
            end = r[:,k]
            tangent = normalize(end-r[:,k+step*3])
            ray = normalize(end-r[:,k+step])
            bound = np.where(tangent>0,HIGH,LOW)
            t = np.divide(bound-end,tangent,out=np.full_like(end,np.inf),where=abs(tangent)>.04).min(1)
            length = np.linalg.norm(r[:,0]-r[:,-1],axis=1)
            limit = np.minimum(10.,1.45*drive+1.)
            stable = ((mask[:,i].min(1)<1.15) & (s.streak>=2) &
                      ((tangent*ray).sum(1)>.91) & (t<=limit) & (t<length*1.45))
            # Exiting points can always be cropped. Extension requires two observations.
            offset = np.where((t<0)|stable,t,0.).clip(-np.minimum(limit,length*.92),limit)
            out += weight*(offset[:,None]*tangent)[:,None]
    return out.clip(LOW,HIGH),r,motion


def features(s, pose):
    n = len(s.q)
    if s.pose[0] == pose[0]:
        q, r, motion = s.q,s.q,np.zeros(3,'f4')
    else:
        q,r,motion = transport(s,pose)
    def flat(x):
        return x.reshape(n,-1) if n else np.empty((0,int(np.prod(x.shape[1:]))),'f4')
    age = float(pose[0]-s.pose[0])
    basis = axes(q)
    dist = np.linalg.norm(q[:,None]-q,axis=3).mean(2)+np.eye(n)*10
    nearest = dist.min(1,initial=4.)
    delta = np.broadcast_to(np.r_[motion[:2]/5.,motion[2]*2.,age],(n,4))
    z = np.column_stack([flat(s.q)/18.,flat(s.past),flat(s.diff),flat((q-r)@basis)/4.,
                         flat(margins(s.q)).clip(-4.,4.)/2.,flat(margins(q)).clip(-4.,4.)/2.,
                         s.conf, (pose[0]-s.seen), s.streak.clip(0,20)/10., nearest,
                         s.links.sum(0),s.links.sum(1), s.votes.sum(0)*.2,s.votes.sum(1)*.2,delta,
                         basis[:,:,0],np.linalg.norm(q[:,0]-q[:,-1],axis=1)/16.])
    assert z.shape==(n,127)
    pairs, values = relations(q,s.links,s.votes*.25)
    return q,z.astype('f4').clip(-6.,6.),pairs,values


class MapHead(JunctionNet):
    def __init__(self):
        super().__init__()
        self.trunk[0] = nn.Linear(127,112)
        self.radius.copy_(torch.tensor([3.4,1.5]))
