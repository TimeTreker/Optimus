"""Isolated, causal feature cache for the 7,073-frame V1.3 readout experiment."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from acs_native import C, H, W
from acs_native_data import ROOT, read, digest
from acs_v12 import ACS12, read_goal
from acs_v12_labels import Stream

OUT = Path('/result')
INDEX = Path('/diag/shards.json')
CHECKPOINT = ROOT / 'epoch-002.pt'
POOL = 10
GRID = (H // POOL, W // POOL)
SCHEMA = 1


def entries():
    src = (ROOT / 'manifest.json').read_bytes()
    m = json.loads(src)
    split = read(INDEX)
    assert m['locked'] == split['locked'] == 6 and digest(src) == split['manifest_sha256']
    tags = split['first_shard_subsets'][0]['tags']
    train = {e['tag']: e for e in m['train']}
    items = [train[tag] for tag in tags]
    assert len(items) == len(set(tags)) == 28
    assert len({e['sha'] for e in items}) == 28
    assert not {e['sha'] for e in m['dev']}.intersection(e['sha'] for e in items)
    assert sum(e['n'] for e in items) == 7073
    assert sum(e['n'] for e in items if e['name'] == 'expert') == 1990
    return items


def atomic(path, data):
    buf = path.with_suffix('.partial')
    buf.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))
    buf.replace(path)


def fingerprint():
    return dict(schema=SCHEMA, checkpoint=digest(CHECKPOINT.read_bytes()),
                sources={s: digest(Path(s).read_bytes()) for s in (
                    'acs_v12.py','acs_native.py','acs_native_stream.py','acs_v12_labels.py',
                    'acs_v12_local.py','cache_acs_v13.py')},
                index=digest(INDEX.read_bytes()), manifest=digest((ROOT / 'manifest.json').read_bytes()),
                grid=list(GRID), tags=[e['tag'] for e in entries()])


def pool_inputs(value, ages, context):
    # Pool only within a frame. Keep sensor availability as a fractional support.
    def pool(x):
        return x.reshape(len(x), GRID[0], POOL, GRID[1], POOL, -1).mean((2,4)).flatten(1,2)
    live = ages[..., 5:].amax(-1, keepdim=True)
    den = pool(live).clamp_min(1.e-6)
    return pool(value * live) / den, pool(ages), pool(context * live) / den


def grid(device='cpu'):
    rows, cols = torch.meshgrid(torch.arange(GRID[0], device=device),
                                torch.arange(GRID[1], device=device), indexing='ij')
    xy = (torch.stack((rows, cols), -1).reshape(-1, 2) + .5) * (.4 * POOL) - 20
    return torch.cat((xy / 40, (xy / 6).sin(), (xy / 6).cos()), -1)


def initialize(threads):
    global model
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    model = ACS12().eval().requires_grad_(False)
    w = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    assert w['stats']['epoch'] == 2 and w['stats']['n'] == 9598
    model.load_state_dict(w['model'])
    model.visual.set_grad_checkpointing(False)
    model.writer.checkpoint_writes = False


@torch.inference_mode()
def extract(e):
    c = Stream(e, 0, supervise=False, hold=-1, drop=False)
    # Reproduce validation, including for training clips. LocalClip's training holdout
    # is explicitly disabled. No supervision object is constructed for image/BEV inputs.
    assert not c.hidden
    tag = e['tag']
    start = time.monotonic()
    state = None
    data = []
    pending = []

    def capture(module, args):
        v, age, _, car, goal, env, _ = args
        x, a, z = pool_inputs(v.float(), age.float(), env.float())
        pending.append(dict(value=x.half(), ages=a.half(), context=z.half(),
                            ego=car.float(), goal=goal.float()))

    handle = model.planner.register_forward_pre_hook(capture)
    try:
        for lo, hi, (raw, _, y, ok, _) in c.batches(n=6, learn=False):
            with torch.autocast('cpu', dtype=torch.bfloat16):
                o = model(raw, state)
            state = o['state']
            row = pending.pop()
            assert not pending
            row.update(y=y, valid=ok, active=o['available'], original=o['xy'].float(),
                       frame=torch.tensor([f.frame for f in raw[0]]),
                       trainable=torch.tensor([all(k not in c.resets for k in range(i-4,i+1))
                                               for i in range(lo,hi)]))
            data.append(row)
            del o
            if hi % 30 == 0 or hi == e['n']:
                atomic(OUT / (tag + '.json'), dict(tag=tag, frames=hi, total=e['n'],
                        elapsed=time.monotonic()-start, state='replay'))
    finally:
        handle.remove()
    batch = {k:torch.cat([v[k] for v in data]).numpy() for k in data[0]}
    assert len(batch['frame']) == e['n'] and np.isfinite(batch['value']).all()
    final = OUT / (tag + '.npz')
    with final.with_suffix('.partial').open('wb') as f:
        np.savez(f, **batch, sha=e['sha'])
    final.with_suffix('.partial').replace(final)
    meta = dict(tag=tag, frames=e['n'], total=e['n'], elapsed=time.monotonic()-start,
                state='cached', valid=int(batch['valid'].all(1).sum()), active=int(batch['active'].sum()))
    atomic(OUT / (tag + '.json'), meta)
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--threads', type=int, default=1)
    args = p.parse_args()
    assert args.workers >= 1 and args.threads >= 1
    src = fingerprint()
    ident = OUT / 'cache.json'
    if ident.exists():
        assert read(ident) == src
    else:
        atomic(ident, src)
    jobs = [e for e in entries() if not (OUT / (e['tag']+'.npz')).exists()]
    jobs.sort(key=lambda e: (e['name']!='expert',-e['n']))
    if jobs:
        with mp.get_context('fork').Pool(min(len(jobs),args.workers),initializer=initialize,
                                          initargs=(args.threads,)) as pool:
            for info in pool.imap_unordered(extract, jobs):
                print(info, flush=True)
    meta = [read(OUT / (e['tag']+'.json')) for e in entries()]
    assert all(e['state']=='cached' for e in meta) and sum(e['frames'] for e in meta)==7073
    atomic(OUT / 'ready.json', meta)


if __name__ == '__main__':
    main()
