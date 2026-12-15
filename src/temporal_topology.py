"""Optional, causal lane readout for MetisBEV. No reference or SD input."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from keyframe_memory import KeyframeMemory, KEYS, paths, project
from topology_memory import LO, HI
from vector_memory import unit

NODE = 24 + 24 + 12 + 16
EDGE = 15
SHIFT_M = .60
KEEP = .30
RESTORE = .65


@dataclass
class Proposals:
    graph: dict
    x: np.ndarray
    history_weight: np.ndarray
    pair: np.ndarray
    edge: np.ndarray
    vote_weight: np.ndarray
    vote_ratio: np.ndarray
    last_vote: np.ndarray


def propose(graph, past, mask):
    """Only direct keyframes registered at t'<t, already in today's ego coordinates."""
    lanes = graph['lanes']
    n = len(lanes)
    center = paths(lanes)[:,0]
    index = {l['id']:i for i,l in enumerate(lanes)}
    old, which, weights = [], [], []
    votes, seen = defaultdict(list), defaultdict(list)
    for age,ids,p,w,links in past:
        assert 0 < age <= 1.500001
        valid = {}
        for uid,j in ids.items():
            i = index.get(uid)
            # Don't count an extrapolated lane's latest direct measurement twice.
            if i is None or age <= lanes[i]['age']+.04:
                continue
            valid[uid] = i
            old.append(p[j,0])
            which.append(i)
            weights.append(w[j]*np.exp(-age/.8))
        for a,b in links:
            if a in valid and b in valid:
                votes[valid[a],valid[b]].append(age)
        seen[age] = set(valid.values())

    # Robust temporal target at each point, not an extrapolation past segment ends.
    den = np.zeros((n,12))
    displacement = np.zeros_like(center)
    if old:
        old = np.stack(old)
        which = np.asarray(which)
        base = center[which]
        h,t,d,cos = project(base,old)
        valid = (cos>.86) & (d<.82)
        direction = (unit(base[:,-1]-base[:,0])*unit(old[:,-1]-old[:,0])).sum(-1)
        valid &= ((direction>.84) & (valid.sum(1)>=7) & (np.median(d,axis=1)<.5))[:,None]
        k = np.arange(len(old))[:,None]
        foot = old[k,h]*(1-t[...,None]) + old[k,h+1]*t[...,None]
        weight = valid * np.asarray(weights)[:,None] / (1+(d/.38)**2)
        np.add.at(den,which,weight)
        np.add.at(displacement,which,weight[...,None]*(foot-base))
        displacement /= np.maximum(den[...,None],1.e-6)
    strength = np.clip(den/2,0,1)
    ij = np.floor((center-LO)*[64/36,2]).astype(int).clip(0,63)
    blocked = mask[ij[:,:,0],ij[:,:,1]]
    existing = {(index[e['from']],index[e['to']]):e for e in graph['successors']}
    degree = np.zeros((n,2))
    for a,b in existing:
        degree[a,0] += 1
        degree[b,1] += 1
    stats = np.asarray([
        [l['confidence'],l['observation_score'],l['age']/1.5,l['sigma_m'],min(1,l['support']/8),
         min(1,l['agreement']/4),l['keys']/8,l['fit_m']/.33,l['added_m']/5,
         l['unconfirmed_s'],*degree[i],blocked[i].mean(),l['age']==0,
         l.get('cut_start',False),l.get('cut_end',False)] for i,l in enumerate(lanes)
    ]).reshape(n,16)
    x = np.concatenate(((center/[28.,16.]).reshape(n,24), displacement.reshape(n,24),
                        strength,stats),axis=1).astype('f4')

    pair, features, edge_weight, ratio, last = [], [], [], [], []
    # A missing directed link needs two earlier, same-direction witnesses.
    # Never generate an edge merely because two centerlines meet.
    for a,b in sorted(existing.keys() | votes.keys()):
        measured = existing.get((a,b))
        hits = votes.get((a,b),[])
        p,q = center[a],center[b]
        gap = q[0]-p[-1]
        u,v = unit(p[-1]-p[-3]),unit(q[2]-q[0])
        if measured is None and (a==b or len(hits)<2 or (b,a) in existing
                                 or lanes[a].get('cut_end') or lanes[b].get('cut_start')
                                 or np.linalg.norm(gap)>2.5 or u@v<.25
                                 or not strength[a].any() or not strength[b].any()):
            continue
        joint = [age for age,ids in seen.items() if a in ids and b in ids]
        vote = sum(np.exp(-t/.8) for t in hits)
        total = sum(np.exp(-t/.8) for t in joint)
        score = vote/max(total,1.e-6)
        age = min(hits,default=0.)
        features.append([measured is not None, (measured or {}).get('confidence',0.),
                         *np.clip(gap/2,-2,2),*u,*v,u@v,len(hits)/8,len(joint)/8,
                         score,age/1.5,degree[a,0],degree[b,1]])
        pair.append([a,b])
        edge_weight.append(min(1.,total/2) if len(joint)>=2 else 0.)
        ratio.append(score)
        last.append(age)
    return Proposals(graph,x,strength.astype('f4'),np.asarray(pair,'i8').reshape(-1,2),
                     np.asarray(features,'f4').reshape(-1,EDGE),np.asarray(edge_weight,'f4'),
                     np.asarray(ratio,'f4'),np.asarray(last,'f4'))


class TopologyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.lane = nn.Sequential(nn.Linear(NODE,96),nn.LayerNorm(96),nn.SiLU(),
                                  nn.Linear(96,96),nn.SiLU(),nn.Linear(96,25))
        self.link = nn.Sequential(nn.Linear(2*NODE+EDGE,64),nn.LayerNorm(64),nn.SiLU(),
                                  nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.lane[-1].weight)
        nn.init.zeros_(self.lane[-1].bias)

    def forward(self,x,pairs):
        lane = self.lane(x)
        # Radial bound per point. The sides share the same translation.
        raw = lane[:,1:].reshape(-1,12,2)
        delta = SHIFT_M * raw / (1+raw.square().sum(-1,keepdim=True)).sqrt()
        return lane[:,0],delta,self.link(pairs).flatten()

    @classmethod
    def load(cls,path,scene_sha):
        saved = torch.load(path,map_location='cpu',weights_only=True)
        if saved['checkpoint'] != scene_sha:
            raise ValueError('Mismatched sensor checkpoint')
        head = cls()
        head.load_state_dict(saved['model'])
        return head.eval().requires_grad_(False)


def edge_inputs(p):
    return np.concatenate([p.x[p.pair[:,0]],p.x[p.pair[:,1]],p.edge],axis=1)


@torch.inference_mode()
def correct(head,p,*,geometry_only=False,fresh_only=False):
    """Readout only. No mutations to storage, votes or observation counters."""
    score,delta,link = head(torch.from_numpy(p.x),torch.from_numpy(edge_inputs(p)))
    score,delta,link = score.sigmoid().numpy(),delta.numpy(),link.sigmoid().numpy()
    lanes = p.graph['lanes']
    ids = [v['id'] for v in lanes]
    edges = [dict(e) for e in p.graph['successors']]
    if not geometry_only:
        for k,(a,b) in enumerate(p.pair):
            if fresh_only and (lanes[a]['age'] or lanes[b]['age']):
                continue
            if not p.edge[k,0] and link[k] >= RESTORE:
                edges.append({'from':ids[a],'to':ids[b],'source':'history','age':float(p.last_vote[k]),
                              'confidence':float(link[k]),'votes':int(round(p.edge[k,9]*8))})
    protected = {e[key] for e in edges for key in ('from','to')}
    active = p.history_weight.any(1)
    curves = paths(lanes)
    shifted = np.clip(curves+delta[:,None],LO,HI)
    corrected = []
    for i,l in enumerate(lanes):
        if not active[i] or (fresh_only and l['age']):
            corrected.append(dict(l))
            continue
        if not geometry_only and score[i]<KEEP and ids[i] not in protected:
            continue
        item = dict(l,source='temporal',observation_source=l['source'],
                    match_score=float(score[i]),shift_m=float(np.linalg.norm(delta[i],axis=-1).mean()))
        item.update({name:q.tolist() for name,q in zip(KEYS,shifted[i])})
        corrected.append(item)
    return dict(p.graph,lanes=corrected,successors=edges,chains=[],readout='temporal')


class TemporalTopology:
    """One instance per stream. With no head the output is unchanged V4 protected."""
    def __init__(self,cuts,head=None,*,fresh_only=False):
        self.fresh_only = fresh_only
        self.memory = KeyframeMemory(cuts,protect_links=True)
        self.head = head

    def observe(self,step,evidence,graph,*,occluded=None):
        if 'readout' in graph or any(e.get('source','sensor')!='sensor' or e.get('age',0)
                                    for e in graph['successors']):
            raise ValueError('Only direct observations can enter memory')
        m = self.memory
        prior = m.read(step,[],evidence,graph,occluded=occluded)
        mask = m.mask
        survey = m.survey
        # Snapshot before update, which can evict the oldest key and record today's.
        past = []
        for (t,ids,p,w),(stamp,links) in zip(survey.frames,survey.votes,strict=True):
            assert stamp == t
            past.append((survey.clock-t,ids,p,w,links))
        m.update(prior,[],graph)
        return propose(m.topology,past,mask)

    def step(self,step,evidence,graph,*,occluded=None):
        p = self.observe(step,evidence,graph,occluded=occluded)
        return correct(self.head,p,fresh_only=self.fresh_only) if self.head is not None else p.graph

    @torch.inference_mode()
    def sensor_step(self,scene,step,rgb,lidar,motion,returns,*,calibration):
        if len(rgb)!=1:
            raise ValueError('Use a separate memory for each stream')
        out = scene(rgb,lidar,motion,returns,calibration=calibration)
        traffic = out['traffic']
        raw = {k:v.float().cpu() for k,v in traffic['lanes'].items() if k!='tokens'}
        graph = scene.traffic.graph.decode(raw)
        space = out['space'].float().softmax(1)
        road = F.interpolate(traffic['topology'][:,:1].float().sigmoid(),size=space.shape[-2:],
                             mode='bilinear',align_corners=False)
        evidence = torch.cat([space,road],1)[0].half().float().cpu().numpy()
        out['observation_graph'] = graph
        with torch.autocast('cpu',enabled=False):
            out['corrected_graph'] = self.step(step,evidence,graph)
        return out
