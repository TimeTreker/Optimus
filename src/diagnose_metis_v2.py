"""Read-only failure analysis on the fixed held replay, never used for fitting or selection."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from cache_topology_v11 import data
from metis_v2 import align, relative, normalize
from topology_v5_data import OUT, read, atomic_json


def diagnose():
    poses = np.load(OUT/'poses.npy')
    marks = read(OUT/'split.json')['routes']
    geometry, count = map(data, ('lane_geometry', 'lane_count'))
    per = []
    for i, entry in enumerate(marks):
        if entry['split'] != 3:
            continue
        k = entry['begin']+29
        t = k+10
        raw = np.load(OUT/'features'/f'{i}.npz')
        ref = geometry[t, :int(count[t]), 0].astype('f4')
        old = geometry[k, :int(count[k]), 0].astype('f4')
        motion = relative(poses[k], poses[t])
        dt = poses[t, 0]-poses[k, 0]
        assert abs(dt-1.) < .005
        moved = align(old, motion)
        p = raw['q'][slice(*raw['offsets'][29:31])]
        b = np.load(OUT/'features'/f'{i}-block.npz')
        q = b['q'][slice(*b['offsets'][9:11])]
        np.testing.assert_allclose(q, align(p, motion), atol=.0001)
        d = np.linalg.norm(moved[:, None]-ref[None], axis=-1)
        cost = d.mean(2)
        a, c = linear_sum_assignment(cost)
        hits = int((cost[a, c] <= 1.).sum())
        # Diagnostic only. Compare nearest points in the same direction in the interior.
        # This is NOT the ordered whole-lane metric and never affects the predictions.
        def overlap(before):
            samples = []
            for x in before:
                local = []
                for y in ref:
                    unit = normalize(np.stack([x[-1]-x[0], y[-1]-y[0]]))
                    if unit[0]@unit[1] < .9:
                        continue
                    valid = ((x[:, 0] > -8) & (x[:, 0] < 28) & (abs(x[:, 1]) < 16))
                    grid = np.linspace(y[:-1], y[1:], 21).reshape(-1, 2)
                    if valid.sum() >= 5:
                        local.append(int((cdist(x[valid], grid).min(1) < .5).sum()))
                samples.append(int(max(local or [0]) >= 5))
            return sum(samples)
        outside = (q[:, :, 0] < -8) | (q[:, :, 0] > 28) | (abs(q[:, :, 1]) > 16)
        per.append(dict(route=entry['route'], travel=float(np.linalg.norm(motion[:2])),
                        sec=float(dt), ref=len(ref), anchor=len(old), reference_hits=hits,
                        overlap_ref=overlap(moved), overlap_pred=overlap(q), pred=len(q),
                        outside=int(outside.any(1).sum()),
                        shifts=cost[a, c].tolist()))
    sums = {k: sum(row[k] for row in per) for k in ('ref', 'anchor', 'reference_hits', 'overlap_ref',
                                                     'overlap_pred', 'pred', 'outside')}
    sums['distance_m'] = np.percentile([r['travel'] for r in per], [0, 50, 100]).tolist()
    sums['median_ordered_error'] = float(np.median([v for r in per for v in r['shifts']]))
    print(sums)
    atomic_json(OUT/'one-second.json', dict(summary=sums, by_route=per))


def uncertainty():
    # A recording is not an independent draw when its path is repeated under another condition.
    rows = read(OUT/'held.json')['by_route']
    entries = [r for r in read(OUT/'split.json')['routes'] if r['split'] == 3]
    paths = sorted({r['path'] for r in entries})
    keys = ['pred', 'target_lanes', 'tp', 'half', 'true_edges', 'target_edges']
    groups = np.zeros((len(paths), 2, len(keys)), 'i8')
    for row, entry in zip(rows, entries, strict=True):
        groups[paths.index(entry['path'])] += [[r[k] for k in keys] for r in row]
    assert len(paths) == 22
    rng = np.random.default_rng(21211)
    draws = rng.integers(len(paths), size=(10000, len(paths)))
    sample = groups[draws].sum(axis=1)
    def rates(group):
        pred, target, hit, half, correct, total = np.moveaxis(group, 2, 0)
        return [2.*hit/(pred+target), half/target, correct/np.maximum(total, 1)]
    intervals = {}
    per = rates(groups)
    for key, y, frame in zip(('f1', 'half_recall', 'successor_recall'), rates(sample), per):
        values = 100*(y[:, 1]-y[:, 0])
        change = frame[:, 1]-frame[:, 0]
        intervals[key] = dict(ci_pp=np.percentile(values, [2.5, 97.5]).tolist(),
                              wins=int((change > 0).sum()), losses=int((change < 0).sum()))
    print('paired path bootstrap', intervals)
    atomic_json(OUT/'uncertainty.json', dict(paths=paths, seed=21211, draws=len(sample), result=intervals))


if __name__ == '__main__':
    diagnose()
    uncertainty()
