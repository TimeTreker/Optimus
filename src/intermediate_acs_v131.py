"""One-off parallel CPU measurements of intermediate, immutable V1.31 checkpoints.

Reuses the fixed panel scorer, its loss and its clip order. Each worker owns
one full clip and an independent temporal state. Only pool counts and window
sums after all clips pass the original frame and label checks.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import cv2
import torch

from measure_acs_v131 import (
    OUT, WEB, ROOT, read, save, digest, path_for, panels, setup, Stream,
    frame_metrics, supervise, verified, combine, amp, attach_packet, rates,
)

DEST = ROOT / 'intermediate'
KEYS = ('coverage', 'road', 'iou', 'free', 'recall', 'precision', 'edge', 'edge_precision', 'gap')
NET = None


@torch.no_grad()
def replay(entry):
    torch.set_num_threads(4)
    start = time.monotonic()
    e = entry
    tag = e['tag']
    clip = Stream(e, 0, hold=-1, drop=False)
    rows = verified(tag, e['sha'])
    state = None
    counts, totals, windows, support = Counter(), Counter(), Counter(), Counter()
    for a in range(0, e['n'], 10):
        b = min(a + 10, e['n'])
        raw, _, _, _, target = clip.window(a, b, False)
        attach_packet(e, raw)
        with amp('cpu'):
            out = NET(raw, state)
            loss, terms, valid = supervise(e, raw, out, target)
        state = out['state']
        assert torch.isfinite(loss)
        if valid['valid']:
            for k, v in dict(total=loss, **terms).items():
                totals[k] += float(v)
                windows[k] += 1
        support.update(valid)
        chart = (out['chart'] >= 0).numpy()
        labels = out['label'].numpy()
        for j, frame in enumerate(raw[0]):
            assert frame.index == a + j
            pred = combine(labels[j], chart[j])
            counts.update(frame_metrics(e, frame, target, rows[frame.index], j, pred))
        del out
        if a % 50 == 0 or b == e['n']:
            print('clip', tag, b, e['n'], round(time.monotonic() - start, 2), flush=True)
    return dict(tag=tag, frames=e['n'], counts=counts, totals=totals, windows=windows, support=support)


def pool(rows):
    def add(key):
        values = Counter()
        for r in rows:
            values.update(r[key])
        return values
    totals, windows, c = map(add, ('totals', 'windows', 'counts'))
    rates_all = rates(c)
    return dict(frames=sum(r['frames'] for r in rows), valid=c['n'], support=add('support'),
                windows=windows, losses={k: totals[k] / n for k, n in windows.items()},
                metrics={k: rates_all[k] for k in KEYS}, false_free=c['bad'], occupied=c['occ'])


def run(groups):
    global NET
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    fixed = read(OUT)
    initial = fixed['rows'][0]
    assert initial['group'] == 0
    sets = panels()
    assert {k: [dict(tag=e['tag'], n=e['n']) for e in block] for k, block in sets.items()} == fixed['panels']
    assert digest(Path('measure_acs_v131.py').read_bytes()) == fixed['version']
    plan = read(ROOT / 'extended/plan.json')
    for i in groups:
        assert i in (1, 2, 3)
        path = path_for(i)
        trained = sum(g['frames'] for g in plan['groups'][:i])
        snapshot = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        assert snapshot['group'] == i and snapshot['progress']['trained'] == trained
        del snapshot
        dest = DEST / f'g{i}'
        dest.mkdir(exist_ok=True, parents=True)
        spec = dict(checkpoint=digest(path.read_bytes()), measure=fixed['version'],
                    script=digest(Path(__file__).read_bytes()))
        if (dest / 'spec.json').exists():
            assert spec == read(dest / 'spec.json')
        else:
            save(dest / 'spec.json', spec)
        NET = setup('cpu', path).eval()
        print('BEGIN', i, trained, flush=True)
        with ProcessPoolExecutor(max_workers=8, mp_context=get_context('fork')) as workers:
            pending = {workers.submit(replay, e): dest / (e['tag']+'.json')
                       for block in sets.values() for e in block if not (dest / (e['tag']+'.json')).exists()}
            for task in as_completed(pending):
                save(pending[task], task.result())
        NET = None
        row = dict(group=i, trained=trained, source=spec)
        for k, entries in sets.items():
            clips = [read(dest / (e['tag']+'.json')) for e in entries]
            result = pool(clips)
            assert all(result[field] == initial[k][field] for field in ('frames', 'valid', 'windows', 'occupied'))
            row[k] = dict(result, clips={r['tag']: pool([r]) for r in clips})
        save(WEB / f'fixed-group-{i}.json', row)
        print('COMPLETE', i, [(k, row[k]['losses']['total'], row[k]['metrics']) for k in sets], flush=True)


if __name__ == '__main__':
    run([int(x) for x in sys.argv[1:]])
