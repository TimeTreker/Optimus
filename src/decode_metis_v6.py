"""Submap decoding, conservative link remapping, and local publication IDs."""
from dataclasses import dataclass
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from metis_v2 import normalize, relative
from refit_topology_v11 import align
from metis_map_v4 import axes
from metis_map_v5 import LOW, HIGH
from metis_map_v6 import features, transport
from decode_metis_v2 import associations


@dataclass
class Output:
    q: np.ndarray
    links: np.ndarray
    sources: np.ndarray
    memory: np.ndarray
    origin: np.ndarray
    age: np.ndarray

    def meta(self):
        from score_metis_v2 import cm
        extra = []
        for k, v in ((0,3),(-1,-4)):
            diff = self.q[:,k]-self.origin[:,k]
            direction = normalize(self.origin[:,k]-self.origin[:,v])
            extend = ((diff*direction).sum(1)>.25) & (self.age>.001)
            for a in np.flatnonzero(extend):
                extra.append([int(a),k,*cm(np.stack([self.origin[a,k],self.q[a,k]]))])
        return dict(carried=int((self.age>.001).sum()), age=self.age.round(3).tolist(),
                    extension=extra, memoryEdges=np.column_stack(np.where(self.memory)).tolist())


def geometry(q):
    d = np.linalg.norm(q[:,None,-1]-q[None,:,0],axis=-1)
    u = normalize(q[:,-1]-q[:,-3])
    v = normalize(q[:,2]-q[:,0])
    return d,u@v.T


def merge(q, adj, score, limit):
    """No chaining. A suppressed lane must match the actual representative, including both ends."""
    order = np.arange(len(q))
    if limit == 0 or len(q)<2:
        return order,adj
    d = np.linalg.norm(q[:,None]-q[None],axis=-1)
    u = normalize(q[:,-1]-q[:,0])
    compatible = ((d.mean(2)<limit)&(d[:,:,[0,-1]].max(2)<limit*1.9)&
                  (u@u.T>.95)&~adj&~adj.T)
    np.fill_diagonal(compatible,False)
    if not compatible.any():
        return order,adj
    parent = order.copy()
    for a in np.argsort(-score,kind='stable'):
        if parent[a] == a:
            child = compatible[a] & (parent==order)
            # Protect a previously retained representative on an exact tie.
            child &= (score<score[a]) | (order>a)
            parent[child] = a
    keep = np.flatnonzero(parent==order)
    new = adj.copy()
    a,b = np.where(adj)
    i,j = parent[a],parent[b]
    gap,cos = geometry(q)
    valid = (i!=j)&(gap[i,j]<1.3)&(cos[i,j]>.45)&~adj[j,i]
    new[i[valid],j[valid]] = True
    return keep,new[np.ix_(keep,keep)]


@torch.inference_mode()
def infer(model, s, pose):
    q,z,pair,x = features(s,pose)
    offset,confidence,estimate = model(*(torch.from_numpy(a) for a in (z,pair,x)))
    delta = offset.numpy()@axes(q).transpose(0,2,1)
    prob = np.zeros(s.links.shape,'f4')
    prob[tuple(pair.T)] = estimate.sigmoid().numpy()
    return q,delta,confidence.sigmoid().numpy()[:,0],prob


def revisit(bank, pose):
    """Only pre-occlusion direct observations with persistent links can donate missing lanes."""
    past = []
    for k in (4,9,16,24,30):
        if len(bank)<=k:
            break
        s = bank[-1-k]
        age = pose[0]-s.pose[0]
        if age>3.0001 or age<=0.:
            break
        n = s.count
        supported = s.direct & (s.votes[:n,:n]>=1.7)
        use = np.flatnonzero(supported.any(0)|supported.any(1))
        if not len(use):
            continue
        q, raw,_ = transport(s,pose)
        past.append((q[use],supported[np.ix_(use,use)],s.conf[use],age,raw[use]))
    return past


def recover(current, past, floor):
    q,links = current.q,current.links
    n = len(q)
    slots = max(2,n//3)
    for old,edges,conf,age,raw in past:
        if slots<=0:
            break
        d = np.linalg.norm(old[:,None]-q[None],axis=-1)
        metric = d.mean(2)
        unit = lambda x: normalize(x[:,-1]-x[:,0])
        good = (metric<1.15)&(d[:,:,[0,-1]].max(2)<2.1)&(unit(old)@unit(q).T>.88)
        a,b = linear_sum_assignment(np.where(good,metric,1.e5))
        take = good[a,b]
        idx = np.full(len(old),-1)
        idx[a[take]] = b[take]
        new = ((metric.min(1,initial=10.)>1.25)&(conf>=floor)&
               (np.linalg.norm(old[:,0]-old[:,-1],axis=1)>1.8)&
               (((raw>=LOW)&(raw<=HIGH)).all(2).sum(1)>=6))
        # One established endpoint required. No chaining from another historic insertion.
        connected = (edges|edges.T)[:,(idx>=0)&(idx<n)].any(1)
        choose = np.flatnonzero(connected & new)
        if not len(choose):
            continue
        choose = choose[np.argsort(-conf[choose])[:slots]]
        keep,_ = merge(old[choose],edges[np.ix_(choose,choose)],conf[choose],1.1)
        choose = choose[keep]
        idx[choose] = len(q)+np.arange(len(choose))
        combined = np.concatenate([q,old[choose]])
        i,j = idx[np.column_stack(np.where(edges))].T
        gap,cos = geometry(combined)
        ok = (i>=0)&(j>=0)&(gap[i,j]<1.35)&(cos[i,j]>.45)&(
            ((i<n)&(j>=len(q)))|((j<n)&(i>=len(q))))
        link = np.pad(links,((0,len(choose)),)*2)
        link[i[ok],j[ok]] = True
        valid = (link.any(0)|link.any(1))[len(q):]
        if not valid.any():
            continue
        picked = choose[valid]
        members = np.r_[np.arange(len(q)),len(q)+np.flatnonzero(valid)]
        q,links = combined[members],link[np.ix_(members,members)]
        mem = links.copy()
        mem[:len(current.q),:len(current.q)] = current.memory
        current = Output(q,links,np.r_[current.sources,np.full(len(picked),-1)],mem,
                         np.concatenate([current.origin,raw[picked]]),np.r_[current.age,np.full(len(picked),age)])
        slots -= len(picked)
    return current


def decode(s, pose, prediction, past, config):
    gain, radius, cut, lifetime_floor, min_conf = config
    start, shift, trust, prob = prediction
    hidden = pose[0]>s.pose[0]
    q = (start+gain*shift).clip(LOW,HIGH).astype('f4')
    gap, cos = geometry(q)
    links = s.links.copy()
    if cut:
        links &= (prob>=cut)&(cos>-.15)&(gap<2.7)
        links |= ((prob>=max(.6,cut)) & (gap<1.2) & (cos>.5) & ~s.links.T & ~np.eye(len(q),dtype=bool))
    score = trust+.18*s.conf+.04*np.minimum(s.streak,6)/6.+.04*(links.any(1)|links.any(0))
    keep, links = merge(q,links,score,radius)
    if hidden:
        elapsed = pose[0]-s.seen
        # Expire even a carried observation according to the last real timestamp.
        use = ((trust[keep]>=min_conf)&(elapsed[keep]<=2.1001)&
               (np.linalg.norm(q[keep,0]-q[keep,-1],axis=-1)>1.))
        keep,links = keep[use],links[np.ix_(use,use)]
        origin = align(s.q,relative(s.pose,pose))[keep]
    else:
        if min_conf:
            # Only hide unsupported singletons. Do not cut a valid junction to improve lane precision.
            use = (trust[keep]>=min_conf)|links.any(0)|links.any(1)
            keep,links = keep[use],links[np.ix_(use,use)]
        origin = s.q[keep]
    memory = links.copy()
    n = int((keep<s.count).sum())
    if not hidden:
        memory[:n,:n] &= s.links[np.ix_(keep[:n],keep[:n])]
        memory[:n,:n] &= ~s.direct[np.ix_(keep[:n],keep[:n])]
    out = Output(q[keep],links,keep,memory,origin,pose[0]-s.seen[keep])
    if lifetime_floor < 1.:
        out = recover(out,past,lifetime_floor)
    return out


class LocalIDs:
    """One-to-one association. Penalize displacement before considering competing assignments."""
    def __init__(self, scale):
        self.old = None
        self.next_id = 0
        self.scale = scale

    def publish(self, q, pose):
        ids = np.full(len(q),-1,'i8')
        if self.old is not None and .001 < pose[0]-self.old[1][0] <= .35:
            prior,prev_pose,last = self.old
            motion = relative(prev_pose,pose)
            if not self.scale:
                a,b = associations(prior,q,motion,1.6)
            else:
                moved = align(prior,motion)
                d = np.linalg.norm(moved[:,None]-q[None],axis=-1)
                mean = d.mean(2)
                ends = d[:,:,[0,-1]].max(2)
                axis = lambda x: normalize(x[:,-1]-x[:,0])
                cos = axis(moved)@axis(q).T
                valid = (mean<=1.6)&(ends<=3.5)&(cos>=.86)
                cost = mean+.45*(1.-cos)+.08*ends
                a,b = linear_sum_assignment(np.where(valid,-np.exp(-cost/self.scale),0.))
                good = valid[a,b]
                a,b = a[good],b[good]
            ids[b] = last[a]
        new = ids<0
        ids[new] = self.next_id+np.arange(new.sum())
        self.next_id += int(new.sum())
        self.old = q,pose,ids
        return ids
