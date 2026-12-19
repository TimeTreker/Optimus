"""Replay the original V1 5k observation stream once. Cache no supervision."""
import multiprocessing as mp
import numpy as np
import torch
from diagnose_metis_v5 import foundation, BASE
from prepare_metis_v4 import OUT, atomic_json, digest
from report_metis_v4 import original, experiment, V1, Branch, Roads, OSM, tokens, candidates
from metis_map_v5 import encode, frame


def observation(stream, i, pose, t):
    snaps, _ = original.advance(i, stream.states, stream.loc, t)
    snap = snaps['full']
    lanes = snap.graph['lanes']
    queries = [int(v['id']) for v in lanes]
    ids = {v: j for j, v in enumerate(queries)}
    adj = np.zeros((len(lanes), len(lanes)), bool)
    for link in snap.graph['successors']:
        adj[ids[link['from']], ids[link['to']]] = True
    q = np.asarray([v['center'] for v in lanes], 'f4').reshape(-1, 12, 2)
    conf = np.asarray([v['confidence'] for v in lanes], 'f4')
    age = (t+1)/10. if t is not None and t < 20 else 0.
    recovery = (36-t)/16. if t is not None and t >= 20 else 0.
    x, _ = tokens(stream.bank, roads, q, conf, adj, pose,
                  None if age else original.data.shared[i, 24:], age, recovery)
    if age > 1.5:
        assert not len(q)
        stream.bank = type(stream.bank)()
    p = candidates(q, adj)
    lines, links, keep, vec, score = frame(encode(x, q, p), p, 0, len(q), 0, len(p), t)
    return (lines, links, vec, score, pose)


@torch.inference_mode()
def clip(c):
    main = Branch()
    trials, cache = {}, {}
    def add(stream, key, phase):
        for number, val in enumerate(observation(stream, i, pose, phase)):
            cache[f'{key}-{j}-{number}'] = val
    x = y = yaw = 0.
    for j in range(100):
        i = c*100+j
        if j:
            _, dx, dy, dtheta = original.data.steps[i]
            x += np.cos(yaw)*dx-np.sin(yaw)*dy
            y += np.sin(yaw)*dx+np.cos(yaw)*dy
            yaw += dtheta
        pose = np.array([j/10., *original.data.poses[i], x, y, yaw])
        if j in (30, 60):
            trials[j] = Branch(main)
        add(main, 0, None)
        for start, stream in trials.items():
            if j-start < 36:
                add(stream, start, j-start)
    assert len(cache) == 172*5
    np.savez(OUT/'old'/f'{c}.npz', **cache)
    return c


if __name__ == '__main__':
    foundation()
    (OUT/'old').mkdir(exist_ok=True)
    experiment.OUT = V1
    original.data = experiment.Cache()
    original.fusion = original.data.load()
    roads = Roads(OSM)
    with mp.get_context('fork').Pool(10) as pool:
        for n, c in enumerate(pool.imap(clip, range(50)), 1):
            if n % 10 == 0:
                print(n, '/ 50')
    atomic_json(OUT/'legacy.json', dict(v4=digest(BASE/'selection.json'), clips=n))
