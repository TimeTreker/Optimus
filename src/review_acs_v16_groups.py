"""Read-only, CPU paired audit of V1.6 group weights. No GPU or training writes."""
import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from acs_staged import amp, ROOT, WEB, read
from acs_v12_labels import Stream
from acs_v12_review import associations, map_score, tracks
from acs_v16 import attach, load_model

DEST = Path('/audit')


def topology(lanes, links, labels, j):
    stats = Counter()
    map_score(stats, lanes, links, labels, j)
    mid = (lanes[:, 5] + lanes[:, 6]) * .5
    core = np.where((mid[:, 0] >= -8) & (mid[:, 0] < 28) & (abs(mid[:, 1]) < 16))[0]
    ref = labels['centers'][j, labels['mask'][j]].numpy()
    src, dst, distance = associations(lanes[core], ref)
    match = dict(zip(dst[distance <= 1], core[src[distance <= 1]]))
    assert len(match) == stats['matches']
    adj = labels['links'][j, 1, :len(ref), :len(ref)].numpy()
    stats.update(raw_links=len(links))
    for u, v in zip(*np.where(adj)):
        if u in match and v in match:
            stats['paired'] += 1
            if np.linalg.norm(lanes[match[u], -1] - lanes[match[v], 0]) <= 4.00001:
                stats['in_range'] += 1
        elif u in match or v in match:
            stats['one'] += 1
    assert stats['correct'] <= stats['in_range'] <= stats['paired'] <= stats['edges']
    return dict(stats)


def audit(net, out, labels, raw, tag):
    # Both sets of predictions are decoded from exactly the same frame features.
    tile = out['tile']
    plain = dict(out, score=net.lanes.publish(tile, False))
    slot = labels['slot']
    line = net.lanes.decode(tile, slot)[0]
    d = (line - labels['centers']).norm(dim=-1).mean(-1)
    q = tile[..., -8:].flatten(1).gather(1, slot).sigmoid()
    target = .5 * torch.exp(-d / 1.5) + .5 * torch.sigmoid(4 * (1 - d))
    for j, f in enumerate(raw[0]):
        row = dict(tag=tag, index=f.index, frame=f.frame)
        if labels['valid'][j, 0]:
            for key, pred in [('with_q', out), ('plain', plain)]:
                lanes, links, _ = tracks(net, pred, j)
                row[key] = topology(lanes, links, labels, j)
            mask = labels['mask'][j]
            row['quality'] = torch.stack([q[j], target[j], d[j]], 1)[mask].tolist()
        yield row


@torch.inference_mode()
def review(group):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    hist = read(WEB / 'group-results.json')[group - 1]
    path = Path('/first/latest.pt') if group == 1 else ROOT / 'groups' / f'group-{group:03}.pt'
    net, step, n = load_model(path, True)
    assert (step, n) == (hist['steps'], hist['trained'])
    ix = read(WEB / 'groups-10k.json')
    entries = {r['tag']: r for r in read(ROOT / 'manifest.json')['dev']}
    first = read(Path('/first/web/paired-frames.json'))
    expected = {(r['tag'], r['index']): r for r in first}
    assert len(expected) == ix['quick_n'] == 904
    start = time.monotonic()
    seen = set()
    print('START', group, step, flush=True)
    dst = DEST / f'g{group:03}.jsonl'
    with dst.with_suffix('.partial').open('x') as handle:
        for tag in ['dev-119', 'dev-212', 'dev-26', 'dev-691']:
            assert tag in ix['quick']
            e = entries[tag]
            clip = Stream(e, 0)
            state = None
            for a, b, (raw, _, _, _, labels) in clip.batches(n=10, learn=False):
                attach(e, raw)
                with amp('cpu'):
                    out = net(raw, state, auxiliary=False)
                state = out['state']
                for row in audit(net, out, labels, raw, tag):
                    key = (tag, row['index'])
                    assert key not in seen and expected[key]['frame'] == row['frame']
                    seen.add(key)
                    for k in ('lanes', 'edges'):
                        assert row.get('with_q', {}).get(k) == expected[key]['V1.6'].get(k)
                    print(json.dumps(row, allow_nan=False), file=handle)
                del out
                handle.flush()
                if b == 10 or b % 50 == 0 or b == e['n']:
                    print('FRAMES', group, tag, b, len(seen), round(time.monotonic()-start, 1), flush=True)
    assert seen == expected.keys()
    dst.with_suffix('.partial').replace(dst)
    return group


if __name__ == '__main__':
    groups = list(map(int, sys.argv[1:]))
    assert len(groups) == len(set(groups)) and all(1 <= g <= 45 for g in groups)
    with mp.get_context('fork').Pool(min(6, len(groups)), maxtasksperchild=1) as pool:
        print('DONE', pool.map(review, groups, chunksize=1))
