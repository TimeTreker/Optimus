"""One-shot matched training benchmarks on disposable weights inside the active Docker worker."""
from copy import deepcopy
from statistics import mean
import time

import numpy as np
import torch

from metis_joint_data import Clip
from metis_joint_stream import Prefetch, StreamClip
from town15_fit_cache import atomic_json


def compare(net, sensors, e, device, root, train_step, optimizer):
    """Measure forward/backward/AdamW and input wait on identical batches with warm filesystem caches."""
    dest = root/'viewer'/('paired-'+device+'.json')
    if dest.exists() or not (root/'paired.enabled').is_file():
        return
    # Use a shadow model and restore both RNGs even on early cancellation.
    with torch.random.fork_rng(devices=[0] if device == 'cuda' else []):
        run(net, sensors, e, device, root, train_step, optimizer, dest)


def run(net, sensors, e, device, root, train_step, optimizer, dest):
    size = 8
    n = 12 if device == 'cuda' else 4
    cache = root/'sensor-blobs-v1'
    clip = Clip(e, sensors)
    assert clip.size >= size*n
    ref = []
    for a in range(0, size*n, size):
        if (root/'yield-request').exists():
            return
        ref.append(clip.batch(a, a+size, 'cpu'))
    with Prefetch(sensors, 'cpu', cache) as loader:
        check = StreamClip(e, sensors, loader.pool, cache)
        for c, a, b, x, y, _ in loader.read(loader.batches(check, 0, size*n, size)):
            for actual, expected in zip((x, y), ref[a//size]):
                if actual.keys() != expected.keys() or any(v.stride() != expected[k].stride() or
                                                            not torch.equal(v, expected[k]) for k, v in actual.items()):
                    raise RuntimeError('Input parity failure')
    del ref, check

    def sync():
        if device == 'cuda':
            torch.cuda.synchronize()

    def serial():
        src = Clip(e,sensors)
        for a in range(0, n*size, size):
            yield src.batch(a, a+size, device)

    def concurrent():
        with Prefetch(sensors, device, cache) as loader:
            src = StreamClip(e, sensors, loader.pool, cache)
            for _, _, _, x, y, _ in loader.read(loader.batches(src, 0, size*n, size)):
                yield x, y

    result = dict(tag=e['tag'], device=device, layout='original', batch=size, steps=n, identical=True, warm=True)
    # ABBA on GPU. Weight copies, initial kernel setup and optimizer allocation are outside timings.
    rows = []
    for kind in (['old', 'new', 'new', 'old'] if device == 'cuda' else ['old', 'new']):
        shadow = deepcopy(net).train()
        opt = optimizer(shadow)
        torch.manual_seed(1907)
        x, y = clip.batch(0, size, device)
        train_step(shadow, x, y)
        opt.step()
        memory = None
        sync()
        started = stamp = time.perf_counter()
        waits, costs, losses = [], [], []
        source = serial() if kind == 'old' else concurrent()
        for x, y in source:
            if (root/'yield-request').exists():
                return
            sync()
            ready = time.perf_counter()
            waits.append(ready-stamp)
            opt.zero_grad(set_to_none=True)
            memory, parts, _ = train_step(shadow, x, y, memory)
            opt.step()
            sync()
            stamp = time.perf_counter()
            costs.append(stamp-ready)
            losses.append(sum(parts.values()))
        if len(losses) != n:
            raise RuntimeError('Interrupted comparison')
        rows.append(dict(kind=kind, seconds=stamp-started, wait=mean(waits), update=mean(costs), losses=losses))
        del opt, shadow, memory
    result['rows'] = rows
    for kind in ('old', 'new'):
        data = [r for r in rows if r['kind'] == kind]
        result[kind] = dict(fps=size*n/mean(r['seconds'] for r in data),
                            data_ms=1000*mean(r['wait'] for r in data),
                            compute_ms=1000*mean(r['update'] for r in data))
    result['max_loss_delta'] = float(np.abs(np.array([r['losses'] for r in rows])-np.array(rows[0]['losses'])).max())
    result['time'] = time.time()
    print('paired', device, result['old'], result['new'], result['max_loss_delta'], flush=True)
    atomic_json(dest, result)
