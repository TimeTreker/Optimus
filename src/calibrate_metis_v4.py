"""Fit-only and development inputs. Never open a reserved feature file for optimization."""
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import torch

from decode_metis_v2 import infer
from metis_map_v4 import LaneRefiner, features, loss
from prepare_metis_v4 import V3, PARENT, OUT, read, atomic_json, digest
from train_metis_v3 import load_checkpoint


def tasks(pilot):
    reserved = {e['index'] for e in read(OUT/'audit.json')['reserve']}
    old = read(PARENT/'prepared.json')['routes']
    expert = read(V3/'extra.json')['routes']
    assert all(r['split'] == 1 and r['index'] not in reserved for r in expert)
    selected = []
    for name, collection, path, split in (('scale', old, PARENT/'features', 1),
                                           ('expert', expert, V3/'experts', 1),
                                           ('dev', old, PARENT/'features', 2)):
        rows = [r for r in collection if r['split'] == split]
        assert rows
        if pilot:
            rows = rows[:2]
        selected.extend((name, path, row) for row in rows)
    return selected


def transform(task):
    name, path, row = task
    tag = name+'-'+str(row['index'])
    batch = []
    for kind, suffix in (('normal', ''), ('block', '-block')):
        if not row[kind][0]:
            continue
        with np.load(path/(str(row['index'])+suffix+'.npz')) as r:
            x, q = r['x'].astype('f4'), r['q']
            pairs = r['pairs'][:, :3].astype('i8')
            result = infer(model, x, q, pairs)
            z, basis = features(x, q, pairs, result)
            assert len(z) == row[kind][2]
            # Read targets only after all features were built.
            goal = (q+r['goal']-result[0])@basis
            valid = r['label'] >= 0
            live = x[:, -4] > .5
            batch.append((z[live], goal[live], valid[live]))
    z, goal, valid = (np.concatenate(col) for col in zip(*batch))
    assert np.isfinite(z).all() and np.isfinite(goal).all()
    np.savez(folder/(tag+'.npz'), z=z.astype('f2'), goal=goal, valid=valid)
    return dict(name=tag, dev=name == 'dev', rows=len(z), frames=row['normal'][1])


def pack(path, rows, dev=False, size=16384):
    items, n = [], 0
    for row in rows:
        if row['dev'] != dev:
            continue
        with np.load(path/(row['name']+'.npz')) as r:
            items.append((r['z'].astype('f4'), r['goal'], r['valid']))
        n += row['rows']
        if n >= size:
            yield tuple(torch.from_numpy(np.concatenate(c)) for c in zip(*items))
            items, n = [], 0
    if items:
        yield tuple(torch.from_numpy(np.concatenate(c)) for c in zip(*items))


def prepare(pilot):
    global folder, model
    torch.set_num_threads(1)
    torch.manual_seed(21213)
    audit = read(OUT/'audit.json')
    if not pilot:
        assert read(OUT/'pilot.json')['audit'] == digest(OUT/'audit.json')
    model = load_checkpoint(V3/'best.pt', audit['summary']['sha']).eval().requires_grad_(False)
    folder = OUT/('pilot' if pilot else 'features')
    folder.mkdir(exist_ok=True)
    jobs = tasks(pilot)
    rows = []
    start = time.monotonic()
    with mp.get_context('fork').Pool(3 if pilot else 14) as pool:
        for n, row in enumerate(pool.imap(transform, jobs, chunksize=3), 1):
            rows.append(row)
            if n % 250 == 0:
                print('encoded', n, '/', len(jobs), round(time.monotonic()-start, 1))
    frames = sum(r['frames'] for r in rows if not r['dev'])
    train = sum(r['rows'] for r in rows if not r['dev'])
    if pilot:
        batch = next(pack(folder, rows))
        net = LaneRefiner()
        obj, _ = loss(net, batch)
        obj.backward()
        assert torch.isfinite(obj) and net.residual.weight.grad.abs().sum() and net.quality.weight.grad.abs().sum()
        print('pilot', obj.item(), len(batch[0]))
    else:
        assert frames == 444863
    atomic_json(OUT/('pilot.json' if pilot else 'prepared.json'),
                dict(audit=digest(OUT/'audit.json'), rows=rows, frames=frames, train=train))
    print('normal frames', frames, 'supervised candidates including re-entry', train)
