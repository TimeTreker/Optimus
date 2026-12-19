"""New experiment only. All V2/V3 artifacts and training inputs are mounted read-only."""
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
import torch

import extend_metis_v3 as prior
import prepare_metis_v2 as prep
from extend_metis_v3 import PARENT, LABELS, ROOT, array, protected_geometry, trace
from prepare_fusion5k import MANIFEST, SOURCE, ARCH
from town15_scene_targets import sensor_motion, require_van
from bev_policy import relative_pose
from topology_v5_data import OUT, read, atomic_json, digest

V3 = Path('/v3')
WEB = OUT/'viewer'
# This gate concerns only offline local mapping. The independent cohort is never used for tuning.
GATE = dict(f1=.50, minCI=0., half_delta=0, link_delta=0, known_precision=.96, stability=.97,
            recovery_tolerance_pp=1., blackout_min_tp_at_one_second=15,
            independent_f1_delta=0., independent_recall_tolerance_pp=1.)


def audit():
    WEB.mkdir(exist_ok=True)
    split = read(PARENT/'split.json')
    model = read(V3/'trained.json')
    v2 = read(PARENT/'trained.json')
    assert v2['meta']['split'] == digest(PARENT/'split.json') == digest(V3/'split.json')
    assert v2['meta']['poses'] == digest(PARENT/'poses.npy')
    assert v2['meta']['sd'] == digest(prep.OSM)
    assert model['sha256'] == digest(V3/'best.pt') == read(V3/'selection.json')['sha']
    assert model['config']['parent'] == v2['sha256']
    assert model['selected'] == 17 and model['config']['normal'][1] == 444863
    assert split['summary']['source'] == digest(SOURCE)
    assert split['summary']['identity']['inventory'] == digest(ARCH/'inventory.json')
    lock = read(Path('/locks.json'))
    assert lock['map_sha256'] == MANIFEST['map_sha256'] and split['summary']['nearest'] >= 68.
    no_train = protected_geometry(lock)
    records = read(V3/'expanded.json')
    assert records['info']['labels'] == digest(LABELS/'split.json') and records['info']['nearest'] >= 68.
    indices = read(LABELS/'split.json')
    excluded = set(indices['training_routes']) | {r['index'] for r in records['extra']}
    assert not excluded.intersection(indices['validation_routes'])
    routes, frames, previous, motion, annotated = map(array, ('route', 'frame', 'previous', 'motion', 'annotated'))
    poses = np.zeros((len(frames), 7), 'f8')
    additional = []
    hashes = {e['sha'] for e in records['extra']} | {r['samples_sha256'] for r in read(ARCH/'inventory.json')['routes']}
    for rid in indices['validation_routes']:
        name = MANIFEST['routes'][rid]['route']
        assert name not in lock['sites']
        folder = ROOT/name
        meta = read(folder/'manifest.json')
        require_van(meta)
        assert meta['status'] == 'complete' and not meta['collision_events']
        assert meta['route']['id'] == name and meta['map_sha256'] == lock['map_sha256']
        assert meta['calibration']['lidar'] == MANIFEST['sensor_rig']['lidar']
        sha = digest(folder/'samples.jsonl')
        assert sha not in hashes
        hashes.add(sha)
        rows = [json.loads(s) for s in (folder/'samples.jsonl').read_text().splitlines()]
        sensor_motion(rows)
        ids = np.flatnonzero(routes == rid)
        a, b = int(ids[0]), int(ids[-1])+1
        assert len(rows) == len(ids) == b-a and annotated[ids].all()
        assert np.array_equal(frames[ids], [r['frame'] for r in rows])
        assert all(abs(r['sim_time_s']-r['capture_times_s']['gnss']) < .003 for r in rows)
        assert ((a <= previous[ids]) & (previous[ids] <= ids)).all()
        assert (previous[a+54:min(a+66, b)] >= a+50).all()
        delta = [relative_pose(rows[previous[k]-a], rows[k-a]) for k in ids]
        np.testing.assert_allclose(motion[ids], delta, atol=1.e-5)
        path, _ = trace([r['label_pose']['xyz_m'][:2] for r in rows])
        nearest = path.distance(no_train)
        assert nearest >= 68.
        poses[a:b] = [[r['sim_time_s'], r['gnss']['latitude'], r['gnss']['longitude'], r['imu']['compass_rad'],
                       r['odom']['x_m'], r['odom']['y_m'], r['odom']['yaw_rad']] for r in rows]
        assert np.isfinite(poses[a:b]).all()
        additional.append(dict(index=rid, route=name, begin=a, end=b, sha=sha, nearest=nearest))
    np.save(OUT/'reserve-poses.npy', poses)
    groups = {k:{e['path'] for e in split['routes'] if e['split'] == k} for k in range(4)}
    assert sum(map(len, groups.values())) == len(set.union(*groups.values()))
    assert split['summary']['frames'] == [25648, 321046, 9598, 9857]
    summary = dict(locked=len(lock['sites']), routes=len(additional), frames=sum(r['end']-r['begin'] for r in additional),
                   nearest=min(r['nearest'] for r in additional), sha=model['sha256'], origin=v2['meta'],
                   normal=model['config']['normal'], block=model['config']['block'])
    print(summary)
    atomic_json(OUT/'audit.json', dict(summary=summary, gate=GATE, reserve=additional))
    atomic_json(WEB/'cohort.json', dict(gate=GATE, summary=summary))


def reserve():
    check = read(OUT/'audit.json')
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    frozen = prior.frozen
    frozen.model, _ = prior.base_scene()
    frozen.model.requires_grad_(False).eval()
    frozen.bev, frozen.detail, frozen.motion, frozen.prev = map(array, ('bev', 'detail', 'motion', 'previous'))
    prep.scene, prep.bev, prep.detail = frozen.model, frozen.bev, frozen.detail
    prep.geometry, prep.connections, prep.count = map(array, ('lane_geometry', 'lane_links', 'lane_count'))
    prep.roads = prior.Roads(prep.OSM)
    prep.poses = np.load(OUT/'reserve-poses.npy', mmap_mode='r')
    folder = OUT/'reserve'
    folder.mkdir(exist_ok=True)
    # Never expose a reserve entry as a training row.
    with mp.get_context('fork').Pool(14) as pool:
        done = list(pool.imap(prior.encode, [(e, folder) for e in check['reserve']]))
    for r in done:
        r['split'] = 4
    assert sum(r['normal'][0] for r in done) == check['summary']['frames']
    atomic_json(OUT/'reserve.json', dict(routes=done, audit=digest(OUT/'audit.json')))
    print('independent recordings', len(done), check['summary']['frames'])


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'audit':
        audit()
    elif stage == 'reserve':
        reserve()
    else:
        from calibrate_metis_v4 import prepare
        prepare(stage == 'pilot')
