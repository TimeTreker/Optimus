"""Audit duplicate candidates and the causal training split before preparing V2."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from bev_policy import relative_pose
from cache_topology_v11 import audit, data, ARCH
from prepare_fusion5k import read_rows, read, atomic_json, digest
from topology_v5_data import OUT

V11 = Path('/v11')
V1 = Path('/v1')


def diagnose():
    counts = Counter()
    cases = []
    for c in range(50):
        for j, row in enumerate(read(V1/f'viewer/clip-{c}.json')):
            q = np.asarray([a for a, _ in row['full']['p']]).reshape(-1, 12, 2)/100.
            y = np.asarray(row['ref']).reshape(-1, 12, 2)/100.
            counts['frames'] += 1
            if len(q) < 2:
                continue
            dist = np.linalg.norm(q[:, None]-q[None], axis=-1)
            near = (dist.mean(-1) <= .55) & (dist[:, :, [0, -1]].max(-1) <= 1.1)
            a, b = np.where(np.triu(near, 1))
            counts['close_pairs'] += len(a)
            counts['frames_with_close_pairs'] += int(bool(len(a)))
            if len(y):
                d = np.linalg.norm(q[:, None]-y[None], axis=-1).mean(-1)
                idx = d.argmin(1)
                valid = d.min(1) <= 1.
                same = (idx[a] == idx[b]) & valid[a] & valid[b]
                counts['same_nearest'] += int(same.sum())
                counts['different_nearest'] += int(((idx[a] != idx[b]) & valid[a] & valid[b]).sum())
                ri, ti = linear_sum_assignment(d)
                hit = set(ri[d[ri, ti] <= 1.])
                counts['both_assigned'] += sum(i in hit and k in hit for i, k in zip(a, b))
                if c == 0 and j == 70:
                    for k, p in enumerate(q):
                        if p[:, 0].min() <= 0 <= p[:, 0].max() and np.min(abs(p[:, 1])) < 1.6:
                            cases.append(dict(query=row['full']['ids'][k], start=p[0].tolist(), end=p[-1].tolist(),
                                              nearest=int(idx[k]), error=round(float(d[k].min()), 4),
                                              close=[int(row['full']['ids'][h]) for h in np.flatnonzero(near[k]) if h != k]))
    info = dict(summary=dict(counts), example=cases)
    atomic_json(OUT/'diagnosis.json', info)
    print(info)


def main():
    (OUT/'viewer').mkdir(exist_ok=True)
    diagnose()
    audit()
    old = read(V11/'encoded.json')
    parts = read(OUT/'split.json')
    assert parts == read(V11/'split.json')
    assert digest(OUT/'split.json') == old['identity']['split']
    assert digest(OUT/'split.npy') == digest(V11/'split.npy')
    assert parts['summary']['source'] == old['identity']['model']
    assert read(OUT/'check.json')['inputs'] == read(V1/'check.json')['inputs']
    route_frame, previous, motion = map(data, ('frame', 'previous', 'motion'))
    raw = np.load(V11/'raw.npy', mmap_mode='r')
    assert old['done'] == old['total'] == sum(parts['summary']['frames'][1:])
    inv = read(ARCH/'inventory.json')
    all_poses = np.zeros((len(route_frame), 7), 'f8')
    for i, (entry, src) in enumerate(zip(parts['routes'], inv['routes'], strict=True)):
        if not entry['split']:
            continue
        a, b = entry['begin'], entry['end']
        rows, _ = read_rows(Path(src['directory']), src['samples_sha256'], src['masks'])
        assert [r['frame'] for r in rows] == route_frame[a:b].tolist()
        assert np.isfinite(raw[a:b]['center']).all() and np.isfinite(raw[a:b]['confidence']).all()
        assert all(abs(r['capture_times_s']['gnss']-r['sim_time_s']) < .003 for r in rows)
        pose = [[r['sim_time_s'], r['gnss']['latitude'], r['gnss']['longitude'], r['imu']['compass_rad'],
                 r['odom']['x_m'], r['odom']['y_m'], r['odom']['yaw_rad']] for r in rows]
        all_poses[a:b] = pose
        check = [relative_pose(rows[previous[k]-a], rows[k-a]) for k in range(a, b)]
        np.testing.assert_allclose(motion[a:b], check, atol=1.e-5)
        if i % 400 == 0:
            print('routes checked', i)
    assert np.isfinite(all_poses).all()
    np.save(OUT/'poses.npy', all_poses)
    meta = dict(split=old['identity']['split'], poses=digest(OUT/'poses.npy'),
                raw=digest(V11/'raw.npy'), sd=digest(Path('/maps/Town15-navigation.osm')))
    atomic_json(OUT/'audit.json', meta)
    print('audit OK', meta)


if __name__ == '__main__':
    main()
