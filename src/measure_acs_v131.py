"""CPU-only learning curves. Evaluate immutable snapshots on unchanged inputs.
No early stopping, model selection, optimizer or mutation of training state.
"""
from collections import Counter
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

from acs_v113_loss import supervise, verified
from evaluate_acs_v131 import (
    setup, SEED, PRIOR, WEB, ROOT, read, save, Stream, attach_packet,
    combine, counts, decode, rates, amp, digest,
)

OUT = WEB / 'fixed-loss.json'
MILESTONES = (0, 4, 10, 20, 30, 40, 45)


def panels():
    m = read(ROOT / 'manifest.json')
    ix = read(WEB / 'groups-10k.json')
    lookup = {e['tag']: e for e in m['train'] + m['dev']}
    # First ordinary recording in each pre-existing group. No selection by results.
    train = [next(t for t in g['tags'] if t.startswith('scale-')) for g in ix['groups'][:4]]
    dev = ix['quick']
    assert len(train) == len(dev) == 4 and len(set(train + dev)) == 8
    assert sum(lookup[t]['n'] for t in dev) == 904
    assert not set(train + dev).intersection(read(ROOT / 'extended/plan.json')['reserved'])
    return {k: [lookup[t] for t in ts] for k, ts in [('train', train), ('dev', dev)]}


def frame_metrics(entry, frame, target, row, j, pred):
    # Reconstruct the same locked reference as the paired replay, after prediction.
    maps = target['maps'][j].numpy()
    state = target['state'][j, 0].numpy()
    assert row['i'] == frame.index and row['frame'] == frame.frame
    assert bool(target['valid'][j, 0]) == row['valid']
    truth = combine(state, maps[:, 1:]) + 32 * (maps[:, 0] & int(row['valid']))
    for cell in row['cells']:
        i = cell['k']
        assert truth[i] & 3 == cell['old']
        truth[i] = (truth[i] & 252) | cell['new']
    if entry['name'] == 'dev':
        ref = read(PRIOR / entry['tag'] / f'{frame.index}.json')
        assert ref['frame'] == frame.frame and np.array_equal(truth, decode(ref['fixed']))
    return counts(truth, pred, row['cells']) if row['valid'] else Counter()


@torch.no_grad()
def measure(net, entries, tick, limit=None):
    total, num, stats, support = Counter(), Counter(), Counter(), Counter()
    frames = 0
    for e in entries:
        clip = Stream(e, 0, hold=-1, drop=False)
        state = None
        end = min(limit or e['n'], e['n'])
        for a in range(0, end, 10):
            b = min(a + 10, end)
            raw, _, _, _, target = clip.window(a, b, False)
            attach_packet(e, raw)
            with amp('cpu'):
                out = net(raw, state)
                loss, terms, valid = supervise(e, raw, out, target)
            state = out['state']
            assert torch.isfinite(loss)
            if valid['valid']:
                for key, v in dict(total=loss, **terms).items():
                    total[key] += float(v)
                    num[key] += 1
            support.update(valid)
            chart = (out['chart'] >= 0).numpy()
            labels = out['label'].numpy()
            rows = verified(e['tag'], e['sha'])
            for j, f in enumerate(raw[0]):
                assert f.index == a + j
                pred = combine(labels[j], chart[j])
                stats.update(frame_metrics(e, f, target, rows[f.index], j, pred))
            frames += b - a
            tick(frames)
            del out
    assert num['total'] and stats['n']
    return dict(frames=frames, windows=num, support=support, valid=stats['n'],
                losses={k: total[k] / n for k, n in num.items()},
                metrics={k: v for k, v in rates(stats).items() if k not in ('height', 'divider')},
                false_free=stats['bad'], occupied=stats['occ'])


def path_for(i):
    if i == 0:
        return SEED
    parent = ROOT if i <= 4 else ROOT / 'extended'
    return parent / 'groups' / f'group-{i:03d}.pt'


def run():
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    sets = panels()
    if sys.argv[1] == 'check':
        model = setup('cpu').eval()
        data = {k: measure(model, entries[:1], lambda _: None, 10) for k, entries in sets.items()}
        assert not any(p.grad is not None for p in model.parameters())
        print('PASS', [(k, d['valid'], d['losses']['total']) for k, d in data.items()])
        return
    spec = {k: [{'tag': e['tag'], 'n': e['n']} for e in entries] for k, entries in sets.items()}
    plan = read(ROOT / 'extended/plan.json')
    version = digest(Path(__file__).read_bytes())
    result = dict(panels=spec, version=version, rows=[])
    if OUT.is_file():
        result = read(OUT)
        assert result['panels'] == spec and result['version'] == version
    done = len(result['rows'])
    assert [row['group'] for row in result['rows']] == list(MILESTONES[:done])
    for i in MILESTONES[done:]:
        path = path_for(i)
        result.update(phase='waiting', group=i, panel=None, frames=0)
        save(OUT, result)
        while not path.exists():
            device = WEB / ('device.json' if i <= 4 else 'extended-device.json')
            if device.exists() and read(device)['state'] in ('error', 'blocked', 'stopped'):
                result['phase'] = 'blocked'
                save(OUT, result)
                return
            time.sleep(45)
        model = setup('cpu', path).eval()
        trained = sum(g['frames'] for g in plan['groups'][:i])
        if i:
            ck = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
            assert ck['progress']['trained'] == trained and ck['group'] == i
            del ck
        row = dict(group=i, trained=trained)
        for key, entries in sets.items():
            def update(n):
                if n % 50 and n < sum(e['n'] for e in entries):
                    return
                result.update(phase='measuring', panel=key, frames=n)
                save(OUT, result)
            update(0)
            row[key] = measure(model, entries, update)
            assert row[key]['frames'] == sum(e['n'] for e in entries)
            print(i, key, row[key]['valid'], row[key]['losses']['total'], flush=True)
        result['rows'].append(row)
        result.update(phase='done' if i == 45 else 'saved', panel=None)
        save(OUT, result)
        del model


if __name__ == '__main__':
    run()
