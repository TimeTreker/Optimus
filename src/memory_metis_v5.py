"""Local ID assignment and bounded short-term history projection. No map or camera lookup."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from metis_v2 import normalize, relative
from refit_topology_v11 import align
from decode_metis_v2 import associations
from metis_map_v5 import LOW, HIGH


def associate(before, current, motion, p, q, strength):
    if not strength or not len(before) or not len(current):
        return associations(before, current, motion, 1.6)
    moved = align(before, motion)
    d = np.linalg.norm(moved[:, None]-current[None], axis=-1)
    mean = d.mean(2)
    ends = d[:, :, [0, -1]]
    direction = normalize(moved[:, -1]-moved[:, 0])@normalize(current[:, -1]-current[:, 0]).T
    valid = (direction >= .86) & (mean <= 1.6) & (ends.max(2) <= 3.5)
    # Allow a weak duplicate to stay unmatched instead of stealing a supported track.
    trust = np.sqrt(p[:, None]*q[None])
    cost = mean+.45*(1.-direction)+.10*ends.max(2)
    benefit = np.exp(-cost/strength)*(.08+trust)
    a,b = linear_sum_assignment(np.where(valid, -benefit, 0.))
    return a[valid[a,b]], b[valid[a,b]]


class Tracks:
    def __init__(self, strength):
        self.previous = None
        self.next_id = 0
        self.strength = strength
        self.trust = None

    def publish(self, q, pose):
        ids = np.full(len(q), -1, 'i8')
        trust = self.trust
        assert trust.shape == (len(q),)
        if self.previous is not None:
            old, stamp, prev, prob = self.previous
            if .001 < pose[0]-stamp[0] <= .35:
                a, b = associate(old, q, relative(stamp, pose), prob, trust, self.strength)
                ids[b] = prev[a]
        new = ids < 0
        ids[new] = self.next_id+np.arange(new.sum())
        self.next_id += new.sum()
        self.previous = q, pose, ids, trust
        return ids


def inside(s):
    return ((s >= LOW) & (s <= HIGH)).all(-1)


def trim(line):
    mask = inside(line)
    idx = np.flatnonzero(mask)
    if len(idx) < 2 or not mask[idx[0]:idx[-1]+1].all():
        return None
    lo, hi = idx[0], idx[-1]
    pts = list(line[lo:hi+1])
    for k, step in ((lo, -1), (hi, 1)):
        if not 0 <= k+step < len(line):
            continue
        x = line[k]
        d = line[k+step]-x
        b = np.where(d > 0, HIGH, LOW)
        t = np.divide(b-x, d, out=np.full_like(d, np.inf), where=d != 0)
        pts.insert(0 if step < 0 else len(pts), x+min(1., t.min())*d)
    return np.asarray(pts)


def project_end(point, near, far, extent):
    ray = normalize(point-far)
    if ray @ normalize(point-near) < .967:
        return None
    b = np.where(ray > 0, HIGH, LOW)
    t = np.divide(b-point, ray, out=np.full_like(ray, np.inf), where=abs(ray) > 1.e-5).min()
    if .2 <= t <= extent:
        return point+t*ray
    return None


class History:
    """Only sensor-supported updates enter the archive. Hidden frames cannot refresh it."""
    def __init__(self):
        self.recent = []

    def observe(self, q, pose):
        self.recent = (self.recent+[(q, pose)])[-2:]

    def project(self, q, pose, allow):
        out, extensions = q.copy(), []
        if len(self.recent) < 2 or not len(q):
            return out, extensions
        (before, t0), (anchor, t1) = self.recent
        age = pose[0]-t1[0]
        if not .001 < age <= 1.5001 or not .001 < t1[0]-t0[0] <= .35:
            return out, extensions
        step = relative(t1, pose)
        drive = float(np.linalg.norm(step[:2]))
        if drive < .15:
            return out, extensions
        a, b = associations(before, anchor, relative(t0, t1), 1.6)
        supported = dict(zip(b, a))
        x, y = associations(anchor, q, step, 2.25)
        ref = align(anchor, step)
        for old, now in zip(x, y):
            if old not in supported:
                continue
            source = anchor[old]
            current = ref[old]
            last = before[supported[old]]
            if np.linalg.norm(source[-1]-source[0]) < 3.:
                continue
            clipped = trim(current)
            if clipped is None or len(clipped) < 3:
                continue
            extra = []
            if allow:
                for k, s in ((0, 1), (-1, -1)):
                    # Only an outward tangent at the same window side in two observations.
                    margins = np.concatenate([source[k]-LOW, HIGH-source[k]])
                    side = margins.argmin()
                    prior = np.concatenate([last[k]-LOW, HIGH-last[k]])[side]
                    if margins[side] > .65 or prior > .9 or not inside(current[k]):
                        continue
                    ray = normalize(source[k]-source[k+3*s])
                    if ray @ normalize(last[k]-last[k+3*s]) < .96:
                        continue
                    length = np.linalg.norm(source[-1]-source[0])
                    point = project_end(current[k], current[k+s], current[k+3*s],
                                        min(5., drive*1.2+.6, .85*length))
                    if point is not None:
                        extra.append((int(now), k, current[k].tolist(), point.tolist()))
                        clipped = np.vstack((point, clipped)) if k==0 else np.vstack((clipped, point))
            if not extra and inside(current).all():
                continue
            dist = np.r_[0., np.cumsum(np.linalg.norm(np.diff(clipped, axis=0), axis=1))]
            if dist[-1] < 1.25:
                continue
            grid = np.linspace(0., dist[-1], 12)
            out[now] = np.column_stack([np.interp(grid, dist, col) for col in clipped.T]).clip(LOW, HIGH)
            extensions.extend(extra)
        return out, extensions
