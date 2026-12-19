"""Optional pure-history cropping. No extrapolation beyond existing oriented polylines."""
import numpy as np
from bev_policy import X_RANGE, Y_RANGE

LOW, HIGH = np.array([X_RANGE, Y_RANGE], dtype='f4').T


def boundary(a, b):
    """Return the exit point of an inside-to-outside segment."""
    d = b-a
    limit = np.where(d > 0., HIGH, LOW)
    t = np.divide(limit-a, d, out=np.full_like(d, np.inf), where=d != 0.)
    return a + np.min(t).clip(0., 1.)*d


def crop_history(lines, adjacency, age):
    """Resample a contiguous, supported interval. Protect connected visible endpoints."""
    if not 0. < age <= 1.5001 or not len(lines):
        return lines
    valid = ((lines >= LOW) & (lines <= HIGH)).all(-1)
    result = lines.copy()
    for i in np.flatnonzero((valid.sum(1) >= 4) & ~valid.all(1)):
        pts = lines[i]
        left, right = np.flatnonzero(valid[i])[[0, -1]]
        if not valid[i, left:right+1].all():
            continue
        # Do not move a junction when its other endpoint is still in view.
        if left and (adjacency[:, i] & valid[:, -1]).any():
            continue
        if right+1 < len(pts) and (adjacency[i] & valid[:, 0]).any():
            continue
        support = pts[left:right+1]
        if left:
            support = np.vstack((boundary(pts[left], pts[left-1]), support))
        if right+1 < len(pts):
            support = np.vstack((support, boundary(pts[right], pts[right+1])))
        dist = np.r_[0., np.linalg.norm(np.diff(support, axis=0), axis=1).cumsum()]
        if dist[-1] < max(2., .45*np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()):
            continue
        grid = np.linspace(0., dist[-1], len(pts))
        result[i] = np.column_stack([np.interp(grid, dist, v) for v in support.T])
    return result
