"""Paired, ordered one-to-one metrics. References are confined to scoring."""
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment

from decode_metis_v2 import associations
from metis_v2 import relative


def measure(q, adj, ids, y, known, positive, previous=None, pose=None):
    d = np.linalg.norm(q.astype('f4')[:, None]-y[None], axis=-1).mean(-1)
    i, j = linear_sum_assignment(d)
    ok = d[i, j] <= 1.
    i, j = i[ok], j[ok]
    half = np.linalg.norm(q.astype('f8')[:, None]-y[None], axis=-1).mean(-1)
    a, b = linear_sum_assignment(half)
    pred = adj[np.ix_(i, i)]
    tp = positive[np.ix_(j, j)] & pred
    fp = pred & known[np.ix_(j, j)] & ~tp
    ndup = 0
    if len(y):
        nearest = d.argmin(1)[d.min(1) <= 1.]
        ndup = len(nearest)-len(np.unique(nearest))
    matched = np.full(len(y), -1, 'i8')
    matched[j] = ids[i]
    cnt = Counter(frames=1, pred=len(q), target_lanes=len(y), tp=len(i),
                  half=int((half[a, b] <= .5).sum()), true_edges=int(tp.sum()),
                  target_edges=int(positive.sum()), edges=int(adj.sum()), fp_known=int(fp.sum()),
                  repeated=ndup, possible=0, both=0, stable=0)
    if previous is not None:
        last, stamp, prev = previous
        if 0 < pose[0]-stamp[0] <= .35:
            u, v = associations(last, y, relative(stamp, pose), .5)
            cnt['possible'] = len(u)
            cnt['both'] = int(((prev[u] >= 0) & (matched[v] >= 0)).sum())
            cnt['stable'] = int(((prev[u] >= 0) & (prev[u] == matched[v])).sum())
    return cnt, (y, pose, matched)


def report(cnt):
    t, p, n = cnt['tp'], cnt['pred'], cnt['target_lanes']
    k, f = cnt['true_edges'], cnt['fp_known']
    return dict(cnt, f1=2*t/max(1, p+n), precision=t/max(1, p), recall=t/max(1, n),
                successor_recall=k/max(1, cnt['target_edges']), edge_precision=k/max(1, k+f),
                stable_rate=cnt['stable']/max(1, cnt['both']), switches=cnt['both']-cnt['stable'])


def phases(t):
    if t is None:
        return ['auto']
    if t < 20:
        return ['blackout']+(['one_second'] if t == 9 else [])
    return ['recovery', 'first6' if t < 26 else 'last10']


def cm(q):
    return np.rint(q*100).astype(int).tolist()


def graph(q, adj, ids, cnt, sides=None):
    return dict(p=cm(q), ids=ids.tolist(), links=np.column_stack(np.where(adj)).tolist(),
                counts=[cnt[k] for k in ('tp', 'half', 'true_edges', 'pred', 'repeated')],
                sides=sides)
