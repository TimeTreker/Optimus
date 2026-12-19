"""Append audited training-only clips to V2 while preserving both evaluation cohorts."""
from collections import Counter
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.ops import unary_union
import torch

import cache_topology_v11 as frozen
import prepare_metis_v2 as prepare
from bev_policy import relative_pose
from metis_v2 import Roads
from prepare_fusion5k import ARCH, CACHE, MANIFEST, SOURCE, digest, read, atomic_json, base_scene
from topology_v5_data import OUT
from town15_scene_targets import EGO_FILTER, require_van, sensor_motion

PARENT = Path('/v2')
LABELS = ARCH/'labels-v2'
ROOT = Path('/experts')


def array(name):
    return np.load(CACHE/(name+'.npy'), mmap_mode='r')


def trace(points):
    line = LineString(points)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    grid = np.linspace(0., arc[-1], max(2, int(arc[-1]/2)+1))
    return line, np.column_stack([np.interp(grid, arc, col) for col in np.asarray(points).T])


def protected_geometry(lock):
    segments = []
    assert len(lock['sites']) == 6
    for name, info in lock['sites'].items():
        p = Path('/sites')/name
        for k, ext in (('manifest', 'json'), ('samples', 'jsonl')):
            assert digest(p/f'{k}.{ext}') == info[k+'_sha256']
        segments.append(LineString([json.loads(s)['label_pose']['xyz_m'][:2]
                                    for s in (p/'samples.jsonl').read_text().splitlines()]))
    return unary_union(segments)


def audit():
    parent = read(PARENT/'trained.json')
    base = read(PARENT/'split.json')
    lock = read(Path('/locks.json'))
    assert parent['sha256'] == digest(PARENT/'best.pt') and parent['selected'] == 8
    assert parent['meta']['split'] == digest(PARENT/'split.json')
    assert parent['meta']['poses'] == digest(PARENT/'poses.npy')
    assert parent['meta']['sd'] == digest(prepare.OSM)
    assert base['summary']['source'] == digest(SOURCE)
    assert read(PARENT/'prepared.json')['meta'] == parent['meta']
    assert base['summary']['identity']['inventory'] == digest(ARCH/'inventory.json')
    plan = read(LABELS/'split.json')
    assert plan['map'] == lock['map_sha256'] == MANIFEST['map_sha256']
    assert plan['ego_filter'] == EGO_FILTER
    assert plan['checkpoint'] == base['summary']['identity']['checkpoint']
    forbidden = protected_geometry(lock)
    inv = read(ARCH/'inventory.json')
    old = {r['route'] for r in inv['routes']}
    seen = {r['samples_sha256'] for r in inv['routes']}
    # Spatial overlap audit only. These coordinates never enter sensor tokens.
    strips = []
    for rec, part in zip(inv['routes'], base['routes'], strict=True):
        if part['split'] == 1:
            continue
        log = Path(rec['directory'])/'samples.jsonl'
        assert digest(log) == rec['samples_sha256']
        xy = [json.loads(line)['label_pose']['xyz_m'][:2] for line in log.read_text().splitlines()]
        strips.append(trace(xy)[1])
    tree = cKDTree(np.concatenate(strips))
    idx = np.load(LABELS/'index.npy')
    ok = np.load(LABELS/'supported.npy')
    total = plan['training']
    assert ok[:total].all() and len(np.unique(idx[:total])) == total
    routes, frames, prev, motion = map(array, ('route', 'frame', 'previous', 'motion'))
    assert set(routes[idx[:total]]) == set(plan['training_routes'])
    assert not set(plan['training_routes']) & set(plan['validation_routes'])
    pose = np.zeros((len(routes), 7), 'f8')
    keep, rejected, reasons = [], [], Counter()
    for rid in plan['training_routes']:
        name = MANIFEST['routes'][rid]['route']
        assert name not in old and name not in lock['sites']
        folder = ROOT/name
        m = read(folder/'manifest.json')
        require_van(m)
        assert m['status'] == 'complete' and not m['collision_events']
        assert m['map_sha256'] == plan['map'] and m['route']['id'] == name
        assert m['route']['coverage_split'] == 'train' and m['calibration']['lidar'] == MANIFEST['sensor_rig']['lidar']
        log = folder/'samples.jsonl'
        sha = digest(log)
        assert sha not in seen
        seen.add(sha)
        rows = [json.loads(s) for s in log.read_text().splitlines()]
        sensor_motion(rows)
        ids = np.flatnonzero(routes == rid)
        a, b = int(ids[0]), int(ids[-1])+1
        assert b-a == len(ids) == len(rows) and np.isin(ids, idx[:total]).all()
        assert np.array_equal(frames[ids], [r['frame'] for r in rows])
        assert all(abs(r['sim_time_s']-r['capture_times_s']['gnss']) < .003 for r in rows)
        assert np.all((a <= prev[ids]) & (prev[ids] <= ids))
        check = [relative_pose(rows[prev[i]-a], rows[i-a]) for i in ids]
        np.testing.assert_allclose(motion[ids], check, atol=1.e-5)
        line, points = trace([r['label_pose']['xyz_m'][:2] for r in rows])
        distance = line.distance(forbidden)
        assert distance >= 68.
        coverage = float((tree.query(points)[0] < 3.).mean())
        entry = dict(index=rid, route=name, begin=a, end=b, sha=sha, nearest=distance, overlap=coverage)
        if coverage >= .90:
            reasons['overlap'] += len(rows)
            rejected.append(entry)
            continue
        pose[a:b] = [[r['sim_time_s'], r['gnss']['latitude'], r['gnss']['longitude'], r['imu']['compass_rad'],
                      r['odom']['x_m'], r['odom']['y_m'], r['odom']['yaw_rad']] for r in rows]
        assert np.isfinite(pose[a:b]).all()
        assert array('annotated')[ids].all()
        keep.append(entry)
    n = sum(e['end']-e['begin'] for e in keep)
    assert n+sum(reasons.values()) == total and n > 0
    np.save(OUT/'expert-poses.npy', pose)
    for path in ('split.json', 'poses.npy', 'split.npy'):
        shutil.copyfile(PARENT/path, OUT/path)
    (OUT/'viewer').mkdir(exist_ok=True)
    info = dict(total=total, frames=n, routes=len(keep), rejected=dict(reasons),
                nearest=min(e['nearest'] for e in keep), previous=parent['sha256'],
                pose=digest(OUT/'expert-poses.npy'), labels=digest(LABELS/'split.json'),
                locked=len(lock['sites']), source=digest(SOURCE))
    atomic_json(OUT/'expanded.json', dict(info=info, extra=keep, rejected=rejected))
    print('audited', info)


def initialize():
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    frozen.model, _ = base_scene()
    frozen.model.requires_grad_(False).eval()
    assert frozen.model.traffic.graph.decode_thresholds == dict(lane_threshold=.35, edge_threshold=.7)
    assert frozen.model.traffic.readout_gain == .25
    frozen.bev, frozen.detail, frozen.motion, frozen.prev = map(array, ('bev', 'detail', 'motion', 'previous'))
    prepare.scene, prepare.bev, prepare.detail = frozen.model, frozen.bev, frozen.detail
    prepare.geometry, prepare.connections, prepare.count = map(array, ('lane_geometry', 'lane_links', 'lane_count'))
    prepare.roads = Roads(prepare.OSM)
    prepare.poses = np.load(OUT/'expert-poses.npy', mmap_mode='r')


class Segment:
    def __init__(self, start, data):
        self.start = start
        self.data = data

    def __getitem__(self, i):
        j = i-self.start
        assert 0 <= j < len(self.data)
        return self.data[j]


def encode(task):
    entry, folder = task
    a, b = entry['begin'], entry['end']
    raw = np.concatenate([frozen.raw(np.arange(i, min(b, i+24))) for i in range(a, b, 24)])
    prepare.raw = Segment(a, raw)
    rid, normal, block = prepare.route((entry['index'], entry, folder))
    return dict(index=rid, split=1, normal=normal, block=block)


def export(pilot):
    expand = read(OUT/'expanded.json')
    info = expand['info']
    assert info['pose'] == digest(OUT/'expert-poses.npy') and info['source'] == digest(SOURCE)
    initialize()
    folder = OUT/('pilot' if pilot else 'experts')
    folder.mkdir(exist_ok=True)
    entries = expand['extra']
    if pilot:
        entries = entries[:2]
    else:
        assert read(OUT/'pilot.json')['info'] == info
    started = time.monotonic()
    results = []
    with mp.get_context('fork').Pool(2 if pilot else 20) as pool:
        for i, rec in enumerate(pool.imap(encode, [(e, folder) for e in entries]), 1):
            results.append(rec)
            if i % 25 == 0:
                print('prepared', i, '/', len(entries), round(time.monotonic()-started, 1), 's')
    sums = {k: np.sum([r[k] for r in results], axis=0).tolist() for k in ('normal', 'block')}
    assert sums['normal'][0] == sum(e['end']-e['begin'] for e in entries)
    if pilot:
        from train_metis_v2 import objective, packs
        from metis_v2 import JointMap
        net = JointMap()
        net.load_state_dict(torch.load(PARENT/'best.pt', map_location='cpu', weights_only=True))
        batch = next(packs(dict(routes=results), folder, 1))
        loss, _ = objective(net, batch, True)
        assert torch.isfinite(loss)
        loss.backward()
        assert net.decoder.center.weight.grad.abs().sum().item() > 0
        print('pilot backward', loss.item())
    atomic_json(OUT/('pilot.json' if pilot else 'extra.json'), dict(info=info, routes=results, **sums))
    print('prepared', sums)


if __name__ == '__main__':
    if sys.argv[1] == 'audit':
        audit()
    else:
        export(sys.argv[1] == 'pilot')
