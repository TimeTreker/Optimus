"""Per-route causal training records. Cold-start recovery replaces all invalid image pairs."""
import copy
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from audit_metis_v2 import V11
from cache_topology_v11 import data, base_scene
from metis_sensors import graph_logits
from metis_v2 import TrackBank, Roads, tokens, relative, align
from topology_v5_data import OUT, read, atomic_json, digest

OSM = Path('/maps/Town15-navigation.osm')


def unpack(rec):
    ids = np.flatnonzero(rec['confidence'] >= .35)
    links = np.unpackbits(rec['edges'][ids], axis=1)[:, ids].astype(bool)
    return rec['center'][ids], rec['confidence'][ids], links


def labels(q, truth):
    """One representative per directed reference. Overlap alone is not a duplicate."""
    n = len(q)
    label = np.full(n, -1, 'i4')
    duplicate = np.zeros(n, bool)
    nearest = np.full(n, 99., 'f4')
    goal = np.zeros_like(q)
    if len(truth) and n:
        d = np.linalg.norm(q[:, None]-truth[None], axis=-1).mean(2)
        i, j = linear_sum_assignment(d)
        close = d[i, j] <= 1.55
        label[i[close]] = j[close]
        goal[i[close]] = truth[j[close]]-q[i[close]]
        nearest = d.min(1)
        duplicate = (label < 0) & (nearest < 1.55) & np.isin(d.argmin(1), label[label >= 0])
    return label, goal, duplicate, nearest


def pairs(q, adj, label, known, edge):
    n = len(q)
    gap = np.linalg.norm(q[:, None, -1]-q[None, :, 0], axis=-1)
    ii, jj = np.where((adj | (gap <= 3.)) & ~np.eye(n, dtype=bool))
    a, b = label[ii], label[jj]
    valid = (a >= 0) & (b >= 0)
    live = np.flatnonzero(valid)
    valid[live] &= known[a[live], b[live]]
    target = np.zeros(len(ii), bool)
    target[valid] = edge[a[valid], b[valid]]
    return np.stack([ii, jj, adj[ii, jj], valid, target], 1).astype('i4')


@torch.inference_mode()
def cold(ids):
    if not len(ids):
        return []
    x = torch.from_numpy(bev[ids]).float()
    y = torch.from_numpy(detail[ids]).float()
    pair = lambda t: torch.stack([t, t], 1)
    s, fine = scene.encoder.align_bev_history(pair(x), pair(y), torch.zeros(len(ids), 3),
                                             use_odometry_prior=scene.prior)
    pred = graph_logits(scene, s, fine)
    result = []
    for center, score, links in zip(pred['center'], pred['presence'].sigmoid(), pred['edges'].sigmoid()):
        ok = score >= .35
        directed = (links[ok][:, ok] >= .7).fill_diagonal_(False)
        result.append((center[ok].numpy(), score[ok].numpy(), directed.numpy()))
    return result


def save_sequence(dst, rows):
    counts = np.array([len(x[0]) for x in rows])
    offsets = np.cumsum(np.r_[0, counts])
    start = np.array([len(x[-1]) for x in rows])
    ptr = np.cumsum(np.r_[0, start])
    p = np.concatenate([x[-1] for x in rows])
    p[:, :2] += np.repeat(offsets[:-1], start)[:, None]
    names = ('x', 'q', 'conf', 'track', 'label', 'goal', 'dup', 'nearest')
    vectors = {k: np.concatenate([x[i] for x in rows]) for i, k in enumerate(names)}
    assert np.isfinite(vectors['x']).all() and np.isfinite(vectors['goal']).all()
    vectors['x'] = vectors['x'].astype('f2')
    np.savez(dst, **vectors, offsets=offsets, ptr=ptr, pairs=p,
             ids=np.array([x[-2] for x in rows], 'i4'))
    return [len(rows), int((counts > 0).sum()), len(vectors['x']), int(vectors['dup'].sum()),
            len(p), int(p[:, -1].sum())]


def route(task):
    idx, entry, folder = task
    a, b = entry['begin'], entry['end']
    # One additional blackout/recovery sequence per route, separate from the intact sequence.
    cut = a+30
    resume = cut+20
    cold_ids = list(range(resume, min(resume+4, b)))
    restarted = cold(cold_ids)
    state = TrackBank()
    intact, extra = [], []
    for i in range(a, b):
        if i == cut:
            branch = copy.deepcopy(state)
            anchor = unpack(raw[i-1])
        q0, conf0, links0 = unpack(raw[i])
        paths = [(state, intact, q0, conf0, links0, 0., 0.)]
        if cut <= i < min(b, resume+16):
            if i < resume:
                age = poses[i, 0]-poses[cut-1, 0]
                if age <= 1.5001:
                    q = align(anchor[0], relative(poses[cut-1], poses[i]))
                    paths.append((branch, extra, q, anchor[1], anchor[2], age, 0.))
                else:
                    branch = TrackBank()
                    paths.append((branch, extra, q0[:0], conf0[:0], links0[:0, :0], age, 0.))
            else:
                rec = restarted[i-resume] if i in cold_ids else (q0, conf0, links0)
                paths.append((branch, extra, *rec, 0., (resume+16-i)/16))
        for bank, records, q, conf, adj, age, recovery in paths:
            features, ids = tokens(bank, roads, q, conf, adj, poses[i], None if age else bev[i], age, recovery)
            # Only after constructing features and updating history can the target be read.
            n = int(count[i])
            y = geometry[i, :n, 0].astype('f4')
            label, goal, duplicate, nearest = labels(q, y)
            p = pairs(q, adj, label, *connections[i, :, :n, :n])
            records.append((features, q, conf, ids, label, goal, duplicate, nearest, i, p))
    stat = save_sequence(folder/f'{idx}.npz', intact)
    augment = save_sequence(folder/f'{idx}-block.npz', extra) if extra else [0]*6
    return idx, stat, augment


def prepare(pilot):
    global scene, raw, poses, bev, detail, geometry, connections, count, roads
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    meta = read(OUT/'audit.json')
    assert digest(OUT/'poses.npy') == meta['poses'] and digest(OSM) == meta['sd']
    assert digest(OUT/'split.json') == meta['split']
    if not pilot:
        assert read(OUT/'pilot.json')['normal'][0] >= 300
    folder = OUT / ('pilot-data' if pilot else 'features')
    folder.mkdir(exist_ok=True)
    scene, _ = base_scene()
    scene.eval().requires_grad_(False)
    torch.save(scene.encoder.history_match.state_dict(), folder/'temporal.pt')
    raw = np.load(V11/'raw.npy', mmap_mode='r')
    poses = np.load(OUT/'poses.npy')
    bev, detail, geometry, connections, count = map(data, ('bev', 'detail', 'lane_geometry',
                                                           'lane_links', 'lane_count'))
    roads = Roads(OSM)
    entries = read(OUT/'split.json')['routes']
    tasks = [(i, e, folder) for i, e in enumerate(entries) if e['split']]
    if pilot:
        tasks = [t for t in tasks if t[1]['split'] == 1][:3]
    results = []
    start = time.monotonic()
    with mp.get_context('fork').Pool(2 if pilot else 18) as pool:
        for idx, a, b in pool.imap(route, tasks, chunksize=3 if not pilot else 1):
            results.append(dict(index=idx, split=entries[idx]['split'], normal=a, block=b))
            if len(results) % 100 == 0:
                print('prepared', len(results), '/', len(tasks), 'elapsed', round(time.monotonic()-start, 2))
    totals = {k: np.sum([r[k] for r in results if r['split'] == 1], 0).tolist() for k in ('normal', 'block')}
    if not pilot:
        assert totals['normal'][1] >= 300000
    atomic_json(OUT/('pilot.json' if pilot else 'prepared.json'), dict(meta=meta, routes=results, **totals))
    print('ready', totals)


if __name__ == '__main__':
    prepare(sys.argv[1] == 'pilot')
