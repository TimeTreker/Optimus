"""A supervised one-step association score. A match is always between two live hypotheses."""
import numpy as np
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment
from metis_v2 import normalize, relative
from refit_topology_v11 import align
from metis_map_v4 import axes


def describe(obs, s, trust):
    q, adj, z, _, pose = obs
    raw = z[:,144:168].reshape(-1,12,2)*np.array([28.,16.], 'f4')
    delta = np.linalg.norm(s-raw, axis=-1)
    meta = np.column_stack([trust, z[:,317:322], z[:,168], z[:,169:171],
                            z[:,211:214], z[:,215], delta[:,[0,11]], delta.mean(1),
                            np.linalg.norm(s[:,-1]-s[:,0],axis=1)/36.,
                            np.minimum(s[:,[0,11]]-[-8,-16],[28,16]-s[:,[0,11]]).clip(0.,3.).reshape(len(s),4)])
    assert meta.shape == (len(q),22)
    return s, raw, meta.astype('f4'), pose


def pair_features(past, present):
    q, raw, context, stamp = past
    s, current, meta, pose = present
    motion = relative(stamp, pose)
    moved = align(q, motion)
    d = np.linalg.norm(moved[:,None]-s[None], axis=3)
    cost = d.mean(2)
    cos = normalize(moved[:,-1]-moved[:,0]) @ normalize(s[:,-1]-s[:,0]).T
    eligible = (cos >= .80) & (cost <= 2.1) & (d[:,:,[0,11]].max(2) <= 4.25)
    a,b = np.where(eligible)
    if not len(a):
        return a, b, np.zeros((0, WIDTH), 'f4')
    basis = axes(s[b])
    diff = (moved[a]-s[b])@basis
    prior = (align(raw[a], motion)-current[b])@basis
    error = cost[a,b]
    values = np.column_stack([context[a], meta[b], diff[:, [0,3,7,11]].reshape(len(a),8),
                              prior[:, [0,3,7,11]].reshape(len(a),8), d[a,b][:,[0,3,7,11]],
                              np.linalg.norm(prior,axis=-1)[:,[0,3,7,11]],
                              error, cos[a,b], error-cost.min(1)[a], error-cost.min(0)[b],
                              eligible.sum(1)[a], eligible.sum(0)[b], np.abs(diff).mean(1),
                              np.abs(prior).mean(1), diff.mean(1), prior.mean(1)])
    assert values.shape[1] == WIDTH
    return a, b, values.astype('f4')


WIDTH = 82


class Matcher(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(WIDTH,64),nn.LayerNorm(64),nn.SiLU(),
                                   nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self, x):
        return self.model(x)[:,0]


def assign(a,b,logit,n,m,temp):
    merit = np.zeros((n,m), 'f4')
    merit[a,b] = 1./(1.+np.exp(np.clip(-logit/temp,-25.,25.)))
    i,j = linear_sum_assignment(-merit)
    eligible = merit[i,j] > 0.
    return i[eligible],j[eligible]


class LearnedTracks:
    def __init__(self, model, temp):
        self.model, self.temp = model, temp
        self.prev = None
        self.next_id = 0
        self.current = None

    @torch.inference_mode()
    def publish(self, q, pose):
        ids = np.full(len(q), -1, 'i8')
        if self.prev is not None:
            obs, key = self.prev
            if .001 < pose[0]-obs[-1][0] <= .35:
                a,b,x = pair_features(obs,self.current)
                logit = self.model(torch.from_numpy(x)).numpy()
                i,j = assign(a,b,logit,len(key),len(q),self.temp)
                ids[j] = key[i]
        lost = ids < 0
        ids[lost] = self.next_id+np.arange(lost.sum())
        self.next_id += int(lost.sum())
        self.prev = self.current, ids
        return ids
