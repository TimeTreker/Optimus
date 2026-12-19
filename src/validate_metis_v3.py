"""Paired metrics for every new epoch, only on the 43 development recordings."""
from collections import defaultdict
from functools import lru_cache
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch

from cache_topology_v11 import data
from decode_metis_v2 import infer
from extend_metis_v3 import PARENT
from score_metis_v2 import phases
from topology_v5_data import OUT, atomic_json, digest, read
from train_metis_v3 import load_checkpoint
from train_topology_v11 import reassigned, summary


@lru_cache(maxsize=1)
def network(epoch, sha):
    path = PARENT/'best.pt' if epoch == 8 else OUT/f'epoch-{epoch:02}.pt'
    return load_checkpoint(path, sha).eval()


def validate(task):
    idx, epoch, sha = task
    assert entries[idx]['split'] == 2
    net = network(epoch, sha)
    out = defaultdict(lambda: np.zeros(7, 'i8'))
    for block in (False, True):
        path = PARENT/'features'/(str(idx)+('-block' if block else '')+'.npz')
        if not path.exists():
            assert block
            continue
        with np.load(path) as r:
            x, q, p, offset, ptr, frames = (r[n] for n in ('x', 'q', 'pairs', 'offsets', 'ptr', 'ids'))
        p = p[:, :3].astype('i8')
        center = infer(net, x, q, p)[0]
        for j, i in enumerate(frames):
            a, b = offset[j:j+2]
            u, v = ptr[j:j+2]
            adj = np.zeros((b-a, b-a), bool)
            src, dst, raw = p[u:v].T
            adj[src-a, dst-a] = raw
            n = int(count[i])
            known, edge = links[i, :, :n, :n].astype(bool)
            score = reassigned(center[a:b], adj, geometry[i, :n, 0].astype('f4'), known & edge)
            for group in phases(j if block else None):
                out[group] += score
    return dict(out)


def track():
    global entries, count, geometry, links
    torch.set_num_threads(1)
    count, geometry, links = map(data, ('lane_count', 'lane_geometry', 'lane_links'))
    entries = read(PARENT/'split.json')['routes']
    dev = [i for i, r in enumerate(entries) if r['split'] == 2]
    assert len(dev) == 43
    rows = []
    with mp.get_context('fork').Pool(4) as pool:
        for epoch in range(8, 19):
            p = PARENT/'best.pt' if epoch == 8 else OUT/f'epoch-{epoch:02}.pt'
            deadline = time.monotonic()+240.
            while not p.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(p)
                time.sleep(2.)
            sha = digest(p)
            sums = defaultdict(lambda: np.zeros(7, 'i8'))
            for r in pool.imap(validate, [(i, epoch, sha) for i in dev]):
                for g, vec in r.items():
                    sums[g] += vec
            groups = {g: summary(arr) for g, arr in sums.items()}
            assert groups['auto']['frames'] == 9598
            if epoch == 8:
                old = read(PARENT/'selection.json')['groups']
                for g, values in groups.items():
                    assert all(v == old[g]['geometry'][k] for k, v in values.items())
            rows.append(dict(epoch=epoch, sha=sha, groups=groups))
            atomic_json(OUT/'viewer'/'validation.json', rows)
            print(epoch, groups['auto']['tp'], groups['auto']['half'], groups['auto']['true_edges'])


if __name__ == '__main__':
    track()
