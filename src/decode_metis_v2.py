"""Inference only. The first three columns of candidate links are the whole inference contract."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from metis_v2 import JointMap, relative, normalize, align
from topology_v5_data import OUT, read, digest


def restore():
    trained = read(OUT/'trained.json')
    assert trained['sha256'] == digest(OUT/'best.pt') and trained['meta'] == read(OUT/'audit.json')
    net = JointMap()
    net.load_state_dict(torch.load(OUT/'best.pt', map_location='cpu', weights_only=True))
    return net.eval().requires_grad_(False)


def candidates(q, adj):
    gap = np.linalg.norm(q[:, None, -1]-q[None, :, 0], axis=-1)
    i, j = np.where((adj | (gap <= 3.)) & ~np.eye(len(q), dtype=bool))
    return np.stack([i, j, adj[i, j]], 1).astype('i8')


@torch.inference_mode()
def infer(net, x, q, p, mode='full'):
    assert p.ndim == 2 and p.shape[1] == 3
    x = torch.as_tensor(x, dtype=torch.float32)
    q = torch.as_tensor(q, dtype=torch.float32)
    bad = torch.ones(len(x), dtype=torch.bool) if mode == 'wrong' else None
    center, obj, edge, _ = net(x, q, torch.as_tensor(p, dtype=torch.long),
                               history=mode != 'noHistory', sd=mode != 'noSD', corrupt=bad)
    # Do not invent a new lane under blackout. Only existing queries can move.
    return center.numpy(), obj.sigmoid().numpy(), edge.sigmoid().numpy()


def suppress(q, links, prob, threshold):
    """Protect branches, directed successors and opposing traffic. No target or map lookup."""
    n = len(q)
    rank = prob[:, 0]*(1.-.45*prob[:, 1])
    if threshold is None:
        return np.arange(n)
    busy = links.any(0) | links.any(1)
    keep = (rank >= threshold) | busy
    direct = normalize(q[:, -1]-q[:, 0])
    cosine = direct@direct.T
    offset = q[:, None]-q[None]
    d = np.linalg.norm(offset, axis=-1)
    side = np.abs(offset[..., 1]*direct[:, None, None, 0]-offset[..., 0]*direct[:, None, None, 1])
    endpoints = d[:, :, [0, -1]]
    near = ((cosine > .96) & (side.mean(2) < .45) & (side.max(2) < 1.)
            & (d.mean(2) < 1.75) & (endpoints.min(2) < .95) & (endpoints.max(2) < 4.5))
    near &= near.T & ~(links | links.T)
    strengths = rank+.05*busy
    for i in np.argsort(-strengths, kind='stable'):
        if not keep[i]:
            continue
        for j in np.flatnonzero(near[i] & keep & (strengths < strengths[i])):
            if (links[j] & ~links[i]).any() or (links[:, j] & ~links[:, i]).any():
                continue
            if prob[j, 1] > .24 or rank[j] < .47:
                keep[j] = False
    return np.flatnonzero(keep)


def decode(q, p, result, threshold, add):
    center, obj, edge = result
    a, b, raw = p.T
    adj = np.zeros((len(q), len(q)), bool)
    adj[a, b] = raw.astype(bool)
    keep = suppress(center, adj, obj, threshold)
    if add < 1.:
        valid = (edge >= add) & (obj[a, 0] > .55) & (obj[b, 0] > .55)
        adj[a[valid], b[valid]] = True
    return center[keep], adj[np.ix_(keep, keep)], keep


def associations(before, after, motion, bound):
    moved = align(before, motion)
    distances = np.linalg.norm(moved[:, None]-after[None], axis=-1)
    cost = distances.mean(2)
    direction = normalize(moved[:, -1]-moved[:, 0]) @ normalize(after[:, -1]-after[:, 0]).T
    valid = (direction >= .86) & (cost <= bound) & (distances[:, :, [0, -1]].max(2) <= 3.5)
    a, b = linear_sum_assignment(np.where(valid, cost+.45*(1-direction), 1.e5))
    return a[valid[a, b]], b[valid[a, b]]


class Identity:
    """Assign new publication IDs only after suppression. Expired IDs are never recycled."""
    def __init__(self):
        self.old = None
        self.next_id = 0

    def publish(self, center, pose):
        ids = np.full(len(center), -1, dtype='i8')
        if self.old is not None:
            before, prev_pose, prev = self.old
            if .001 < pose[0]-prev_pose[0] <= .35:
                a, b = associations(before, center, relative(prev_pose, pose), 1.6)
                ids[b] = prev[a]
        mask = ids < 0
        ids[mask] = self.next_id+np.arange(mask.sum())
        self.next_id += int(mask.sum())
        self.old = center, pose, ids
        return ids
