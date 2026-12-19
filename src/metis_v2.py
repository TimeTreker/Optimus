"""V2 sparse, causal lane queries. No scene labels, GPS coordinates or route choices in learned inputs."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

from sd_local_map import metric, NavigationRoads
from refit_topology_v11 import align

# Current BEV, aligned historical BEV, candidate geometry/context, history topology, SD and masks.
BEV = 72
INFO = 40
MEMORY = 32
SD = 12
WIDTH = 2*BEV+INFO+MEMORY+SD+4
# Last four scalars: present, past feature valid, blackout age, recovery age gate.


def normalize(v):
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-6)


def relative(old, now):
    dx, dy, yaw = now[4:]-old[4:]
    c, s = np.cos(old[6]), np.sin(old[6])
    return np.array([dx*c+dy*s, dy*c-dx*s, yaw], 'f4')


class Roads:
    """Only quantized SD segments and connectivity. No lane-level map."""
    def __init__(self, path):
        nav = NavigationRoads(path)
        p = nav.p
        self.points = np.linspace(p[:, 0], p[:, 1], 9, axis=1).reshape(-1, 2)
        self.tree = cKDTree(self.points)
        self.unit = normalize(p[:, 1]-p[:, 0])
        self.branch = np.array([len(nav.next[i]) > 1 or nav.junction[i] for i in range(len(p))])

    def features(self, q, pose):
        if not len(q) or not np.isfinite(pose[1:4]).all():
            return np.zeros((len(q), SD), 'f4')
        a = pose[3]-np.pi/2
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        p = q[:, [1, 5, 10]]@rot.T + metric(*pose[1:3])
        d, ix = self.tree.query(p)
        direction = normalize(q[:, [2, 6, 11]]-q[:, [0, 4, 9]])@rot.T
        cosine = (self.unit[ix//9]*direction).sum(-1)
        delta = self.points[ix]-p
        lateral = delta[:, :, 1]*direction[:, :, 0]-delta[:, :, 0]*direction[:, :, 1]
        val = np.stack([np.exp(-d/4), cosine, (lateral/6).clip(-1, 1), self.branch[ix//9]], -1)
        return (val * (d < 9)[..., None]).reshape(-1, SD).astype('f4')


def pool(bev, q):
    """Pool sensor tokens at the entrance, middle, and exit of each ordered candidate."""
    ij = np.floor((q+[8., 16.])/[1.125, 1.]).astype(int)
    inside = ((ij >= 0) & (ij < 32)).all(-1)
    i, j = ij.clip(0, 31).transpose(2, 0, 1)
    values = bev[:, i, j].transpose(1, 2, 0).astype('f4') * inside[..., None]
    return values.reshape(len(q), 3, 4, 24).mean(2).reshape(len(q), BEV)


def context(q, conf, links):
    n = len(q)
    x = np.zeros((n, INFO), 'f4')
    if not n:
        return x
    x[:, :24] = (q/[28., 16.]).reshape(n, 24)
    x[:, 24] = conf
    x[:, 25:27] = np.stack([links.sum(1), links.sum(0)], 1).clip(0, 3)/3
    vec = q[:, -1]-q[:, 0]
    unit = normalize(vec)
    x[:, 27:29] = unit
    x[:, 29] = np.linalg.norm(vec, axis=1)/36
    if n == 1:
        return x
    d = np.linalg.norm(q[:, None]-q[None], axis=-1)
    cos = unit@unit.T
    mean = d.mean(-1)
    valid = (cos > .85) & ~np.eye(n, dtype=bool)
    ix = np.arange(n)
    other = np.argmin(np.where(valid, mean, 1.e5), 1)
    ok = valid[ix, other] & (mean[ix, other] < 4.)
    i, k = ix[ok], other[ok]
    if len(i):
        side = (q[k]-q[i]) * np.stack([-unit[i, 1], unit[i, 0]], 1)[:, None]
        x[i, 30:40] = np.stack([conf[k], mean[i, k]/4., d[i, k, 0]/6., d[i, k, -1]/6.,
                                  cos[i, k], np.abs(side.sum(2)).mean(1), x[k, 29]-x[i, 29],
                                  links[i, k], links[k, i], (mean[i] < 1.).sum(1)-1], 1)
    return x


class TrackBank:
    """One-to-one prediction history, independent from location evidence. No support promotion."""
    def __init__(self):
        self.next_id = 0
        self.old = None

    def update(self, q, conf, links, pose, feature, blocked=False):
        n = len(q)
        h = np.zeros((n, MEMORY), 'f4')
        past = np.zeros((n, BEV), 'f4')
        ids = np.full(n, -1, 'i8')
        life = np.ones(n, 'i4')
        if self.old is not None:
            point, score, degree, t, f, uid, span = self.old
            dt = pose[0]-t[0]
            if .001 < dt < 1.51 and len(point) and n:
                old = align(point, relative(t, pose))
                cos = normalize(q[:, -1]-q[:, 0]) @ normalize(old[:, -1]-old[:, 0]).T
                dist = np.linalg.norm(q[:, None]-old[None], axis=-1)
                d = dist.mean(-1)
                ok = (d <= 1.6) & (cos >= .86) & (dist[:, :, [0, -1]].max(-1) <= 3.5)
                a, b = linear_sum_assignment(np.where(ok, d+.45*(1-cos), 1.e4))
                i, j = a[ok[a, b]], b[ok[a, b]]
                ids[i] = uid[j]
                life[i] = span[j] + int(not blocked)
                past[i] = f[j]
                h[i, :24] = ((old[j]-q[i])/2).reshape(len(i), 24)
                h[i, 24] = score[j]
                h[i, 25:27] = degree[j]
                h[i, 27] = np.minimum(span[j], 10)/10
                h[i, 28] = d[i, j]
                h[i, 29] = cos[i, j]
                h[i, 30] = dt/1.5
                h[i, 31] = 1.
        new = ids < 0
        ids[new] = np.arange(new.sum()) + self.next_id
        if not blocked:
            self.next_id += int(new.sum())
            degree = np.stack([links.sum(1), links.sum(0)], 1).clip(0, 3)/3.
            self.old = q, conf, degree, pose, feature, ids, life
        return h, past, ids


def tokens(bank, roads, q, conf, links, pose, bev, age=0., recovery=0.):
    """Never pass a current observation during an outage."""
    if age and bev is not None:
        raise ValueError('blackout cannot use current BEV')
    cur = pool(bev, q) if not age else np.zeros((len(q), BEV), 'f4')
    hist, prev, ids = bank.update(q, conf, links, pose, cur, bool(age))
    flags = np.zeros((len(q), 4), 'f4')
    flags[:, 0] = not age
    flags[:, 1] = hist[:, 31]
    flags[:, 2] = age/1.5
    flags[:, 3] = recovery
    features = np.concatenate([cur, prev, context(q, conf, links), hist, roads.features(q, pose), flags], 1)
    return features.astype('f4'), ids


class SparseMetisBEV(nn.Module):
    """Re-use the trained MetisBEV query/key/skip projections on three local regions."""
    def __init__(self, prior):
        super().__init__()
        self.query = nn.Linear(24, 16)
        self.key = nn.Linear(24, 16)
        self.skip = nn.Linear(24, 1)
        if prior is not None:
            with torch.no_grad():
                for name in ('query', 'key', 'skip'):
                    layer = getattr(self, name)
                    layer.weight.copy_(prior[name+'.weight'][:, :, 0, 0])
                    layer.bias.copy_(prior[name+'.bias'])
        self.readout = nn.Sequential(nn.Linear(BEV*2, 64), nn.LayerNorm(64), nn.SiLU())

    def forward(self, current, previous, flags):
        x, h = (v.reshape(-1, 3, 24) for v in (current, previous))
        logits = (self.query(x)*self.key(h)).sum(-1)/4-self.skip(x).squeeze(-1)
        weight = logits.sigmoid()*flags[:, 1:2]
        weight = torch.where(flags[:, :1] > 0, weight, flags[:, 1:2])
        y = torch.cat([x*flags[:, :1, None], h*weight[:, :, None]], 2)
        return self.readout(y.flatten(1))


class LaneMemoryFusion(nn.Module):
    """Causal prediction track and directed road context. One observation cannot vote twice."""
    def __init__(self):
        super().__init__()
        self.observation = nn.Sequential(nn.Linear(INFO+4, 64), nn.LayerNorm(64), nn.SiLU())
        self.track = nn.Sequential(nn.Linear(MEMORY, 48), nn.SiLU(), nn.Linear(48, 64))
        self.road = nn.Sequential(nn.Linear(SD, 32, bias=False), nn.SiLU(), nn.Linear(32, 64, bias=False))
        self.quality = nn.Sequential(nn.Linear(SD+6, 24), nn.SiLU(), nn.Linear(24, 1))
        self.gate = nn.Linear(128, 64)
        self.fuse = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64), nn.SiLU())

    def forward(self, bev, info, history, sd, flags):
        cur = bev + self.observation(torch.cat([info, flags], 1))
        old = self.track(history)*history[:, 31:32]
        gate = self.gate(torch.cat([cur, old], 1)).sigmoid()
        quality = self.quality(torch.cat([sd, info[:, 24:30]], 1))
        combined = cur + gate*old + .25*quality.sigmoid()*self.road(sd)
        return self.fuse(combined), quality[:, 0]


class DirectedInstanceDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.center = nn.Linear(64, 24)
        self.objectness = nn.Linear(64, 2)
        self.outgoing = nn.Linear(64, 16)
        self.incoming = nn.Linear(64, 16)
        self.connect = nn.Sequential(nn.Linear(37, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.center.weight)
        nn.init.zeros_(self.center.bias)

    def forward(self, z, q, pair):
        delta = self.center(z).reshape(-1, 12, 2)
        delta = delta*.38/torch.sqrt(1.+delta.square().sum(-1, keepdim=True))
        center = q+delta
        a, b = pair[:, 0], pair[:, 1]
        gap = (center[b, 0]-center[a, -1])/3.
        u = F.normalize(center[:, -1]-center[:, -2], dim=-1, eps=.01)[a]
        v = F.normalize(center[:, 1]-center[:, 0], dim=-1, eps=.01)[b]
        edge = torch.cat([self.outgoing(z)[a], self.incoming(z)[b], gap,
                          (u*v).sum(-1, keepdim=True), (u[:, :1]*v[:, 1:]-u[:, 1:]*v[:, :1]),
                          pair[:, 2:3].float()], 1)
        return center, self.objectness(z), self.connect(edge)[:, 0]


class JointMap(nn.Module):
    """Joint gradients reach temporal sensor matching, map gates and directed readout."""
    def __init__(self, prior=None):
        super().__init__()
        self.bev = SparseMetisBEV(prior)
        self.memory = LaneMemoryFusion()
        self.decoder = DirectedInstanceDecoder()

    def forward(self, x, q, pair, *, corrupt=None, history=True, sd=True):
        current, prev, info, h, road, flags = x.split([BEV, BEV, INFO, MEMORY, SD, 4], dim=1)
        if not history:
            h = torch.zeros_like(h)
            flags = flags.clone()
            flags[:, 1] = 0
        if not sd:
            road = torch.zeros_like(road)
        elif corrupt is not None:
            # Invert road direction and laterally offset the coarse SD sample. No new observation.
            corrupt = corrupt & (road.abs().sum(1) > 0)
            road = road.clone()
            road[corrupt, 1::4] *= -1
            road[corrupt, 2::4] = (road[corrupt, 2::4]+.65).clamp(-1, 1)
        z = self.bev(current, prev, flags)
        z, quality = self.memory(z, info, h, road, flags)
        return (*self.decoder(z, q, pair), quality)
