"""Causal endpoint refinement and directed pair features. No labels in this module."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import report_metis_v4 as frozen
from decode_metis_v2 import infer
from metis_map_v4 import features, predict, axes, CHANNELS
from metis_v2 import normalize

WIDTH = CHANNELS + 5 + 24 + 4
PAIR = 12
LOW = np.array([-8., -16.], 'f4')
HIGH = np.array([28., 16.], 'f4')


def encode(x, q, pairs):
    """Shared for clips and single-frame inference. No cross-frame reductions."""
    assert pairs.shape[1] == 3
    pre = infer(frozen.foundation, x, q, pairs)
    z, basis = features(x, q, pairs, pre)
    moved, quality = predict(frozen.net, z, basis, pre[0])
    live = frozen.blend(pre[0], moved, frozen.policy['auto'][0])
    n = len(q)
    basis = axes(live)
    diff = (live-pre[0]) @ basis
    margins = np.minimum(live-LOW, HIGH-live)[:, [0, -1]].clip(0., 4.)
    vector = np.concatenate([z, quality, diff.reshape(n, 24), margins.reshape(n, 4)], 1)
    assert vector.shape == (n, WIDTH) and np.isfinite(vector).all()
    return pre[0], moved, quality, vector, pre[2]


def relations(q, adj, score):
    gap = q[None, :, 0] - q[:, None, -1]
    d = np.linalg.norm(gap, axis=2)
    a, b = np.where(((d < 3.5) | adj) & ~np.eye(len(q), dtype=bool))
    u = normalize(q[a, -1]-q[a, -3])
    v = normalize(q[b, 2]-q[b, 0])
    delta = gap[a, b]
    dot = lambda i, j: (i*j).sum(1)
    cross = lambda i, j: i[:, 0]*j[:, 1]-i[:, 1]*j[:, 0]
    values = np.column_stack([adj[a,b], score[a,b], d[a,b].clip(0, 6)/3.,
                              dot(u,v), cross(u,v), dot(u,delta), cross(u,delta), dot(v,delta),
                              cross(v,delta), adj[b,a], adj.sum(1)[a]/4., adj.sum(0)[b]/4.])
    return np.stack([a, b], 1), values.astype('f4').clip(-5., 5.)


def frame(encoded, pairs, a, b, u, v, phase=None):
    base, candidate, prob, vec, edge = encoded
    raw = np.zeros((b-a, b-a), bool)
    score = np.zeros(raw.shape, 'f4')
    left, right, directed = pairs[u:v].T
    raw[left-a, right-a] = directed
    score[left-a, right-a] = edge[u:v]
    hidden = phase is not None and phase < 20
    age = (phase+1)/10. if hidden else 0.
    q, adj, keep = frozen.views(base[a:b], candidate[a:b], prob[a:b], raw, age,
                                phase is not None and not hidden)['full']
    return q, adj, keep, vec[a:b][keep], score[np.ix_(keep, keep)]


class JunctionNet(nn.Module):
    """Incident-edge messages and separate precision, offset and successor readouts."""
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(WIDTH, 112), nn.LayerNorm(112), nn.SiLU(),
                                   nn.Linear(112, 64), nn.SiLU())
        self.ends = nn.Linear(64, 24)
        self.message = nn.Sequential(nn.Linear(24+PAIR, 32), nn.SiLU(), nn.Linear(32, 17))
        self.fused = nn.Sequential(nn.Linear(80, 80), nn.LayerNorm(80), nn.SiLU(),
                                   nn.Linear(80, 64), nn.SiLU())
        self.output = nn.Linear(64, 26)
        nn.init.zeros_(self.output.bias)
        nn.init.zeros_(self.output.weight)
        self.register_buffer('radius', torch.tensor([2.35, 1.1]))

    def forward(self, z, pairs, values):
        h = self.trunk(z)
        start, end = self.ends(h).chunk(2, 1)
        a, b = pairs.T
        m = self.message(torch.cat([end[a], start[b], values], 1))
        active = m[:, -1:].sigmoid()*.7+values[:, :1]*.3
        parts = (m[:, :16]*active).chunk(2, 1)
        send = h.new_zeros((len(h), 8)).index_add_(0, a, parts[0])
        receive = h.new_zeros((len(h), 8)).index_add_(0, b, parts[1])
        y = self.output(h+self.fused(torch.cat([h, send, receive], 1)))
        return self.radius*torch.tanh(y[:, :24].reshape(-1, 12, 2)), y[:, 24:], m[:, -1]


def objective(net, batch):
    z, p, features, goal, meta, edge = batch
    shift, confidence, link = net(z, p, features)
    valid, connected = meta.T
    before = goal.norm(dim=2).mean(1)
    dist = (shift-goal).norm(dim=2).mean(1)
    a = F.smooth_l1_loss(shift, goal, beta=.3, reduction='none').mean(2)
    weight = valid*(1.+.95*connected)*(1.+.45*((before>.6) & (before<1.8)))
    err = a.mean(1)+.18*a[:, ::11].mean(1)+.31*torch.sigmoid((dist-1.)/.11)+.17*torch.sigmoid((dist-.5)/.075)
    geom = (err*weight).sum()/weight.sum().clamp_min(1.)
    confidence_label = torch.stack([valid*(dist.detach()<=1.), valid*(before<=1.)], 1)
    calibration = F.binary_cross_entropy_with_logits(confidence, confidence_label)
    known, target = edge.T
    mask = known*(1.+.8*target)
    topology = (F.binary_cross_entropy_with_logits(link, target, reduction='none')*mask).sum()/mask.sum().clamp_min(1.)
    total = geom+.36*calibration+.33*topology
    return total, torch.stack([total, geom, calibration, topology]).detach()


def apply_delta(q, delta, gain):
    return np.clip(q+gain*delta, LOW, HIGH).astype('f4') if gain else q


def attach(q, adj, probability, threshold):
    if threshold >= 1. or not len(q):
        return adj
    # New edges require compatible local geometry and both endpoints to exist.
    u = normalize(q[:, -1]-q[:, -3])
    v = normalize(q[:, 2]-q[:, 0])
    distance = np.linalg.norm(q[:, None, -1]-q[None, :, 0], axis=2)
    extra = ((probability >= threshold) & (distance < 1.65) & (u@v.T > .25)
             & ~np.eye(len(q), dtype=bool) & ~adj.T)
    return adj | extra
