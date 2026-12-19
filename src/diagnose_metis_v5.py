"""Decompose V4 topology errors. Diagnostic reference geometry is never a model input."""
from collections import Counter
from pathlib import Path
import multiprocessing as mp
import numpy as np
from scipy.optimize import linear_sum_assignment
import report_metis_v4 as v4
from decode_metis_v2 import associations
from metis_v2 import relative
from refit_topology_v11 import align
from prepare_metis_v4 import OUT, read, atomic_json, digest
from score_metis_v2 import phases

BASE = Path('/baseline')


def foundation():
    v4.OUT = BASE
    trained = v4.load()
    check = read(BASE/'audit.json')
    assert trained['sha256'] == '1fa3884ebdef02514c25ddd25c6e9722b3211d9cc8880fb4fb1196d2b3050ec8'
    assert check['summary']['locked'] == 6 and check['summary']['nearest'] >= 68.
    assert digest(Path('/v2/split.json')) == check['summary']['origin']['split']
    assert digest(Path('/v2/poses.npy')) == check['summary']['origin']['poses']
    return trained


def assign(q, y, adj, positive):
    dist = np.linalg.norm(q[:, None]-y[None], axis=-1).mean(-1)
    a, b = linear_sum_assignment(dist)
    good = dist[a, b] <= 1.
    match = np.full(len(y), -1)
    match[b[good]] = a[good]
    u, v = np.where(positive)
    both = (match[u] >= 0) & (match[v] >= 0)
    one = (match[u] >= 0) ^ (match[v] >= 0)
    hit = adj[match[u[both]], match[v[both]]].sum()
    return Counter(frames=1, lanes=len(y), pred=len(q), tp=int(good.sum()), edges=len(u),
                   neither=int((~(one|both)).sum()), single=int(one.sum()), both=int(both.sum()),
                   missing=int(both.sum()-hit), correct=int(hit)), match


def diagnose(entry):
    rows = []
    previous = None
    start = entry['begin']
    for i, phase, raw, delta, quality, adj in v4.frames(entry):
        q, links, keep = v4.views(raw, delta, quality, adj, (phase+1)*.1 if phase is not None and phase < 20 else 0.,
                                  phase is not None and phase >= 20)['full']
        (y, known, positive), _, frame = v4.reference(i)
        pose = v4.poses[i]
        stats, match = assign(q, y, links, positive)
        if phase == 0:
            previous = None
        if previous is not None:
            p, last, truth, idx = previous
            a, b = associations(truth, y, relative(last, pose), .5)
            u, v = associations(p, q, relative(last, pose), 1.6)
            pred = dict(zip(u, v))
            reverse = set(v)
            for before, now in zip(idx[a], match[b]):
                if min(before, now) < 0:
                    continue
                if pred.get(before) != now:
                    stats['competing' if before in pred or now in reverse else 'lost'] += 1
        previous = q, pose, y, match
        if i == start+29 and phase is None:
            anchor = y, positive, pose, q, links
        if phase is None:
            geom = assign(delta, y, adj, positive)[0]
            stats.update(dict(unfiltered=geom['correct'], unfiltered_both=geom['both']))
        if phase == 9:
            org, orig, old, estimate, link = anchor
            motion = relative(old, pose)
            trans = align(org, motion)
            # Oracle overlap diagnostic only. No output graph is derived from the references.
            z = np.linalg.norm(trans[:, None]-y[None], axis=-1).mean(-1)
            u,v = np.where(positive)
            overlap = (z.min(0) <= 1.) if len(org) else np.zeros(len(y), bool)
            stats['overlap'] = int((overlap[u] & overlap[v]).sum())
            stats['anchor_edges'] = int(orig.sum())
            stats['anchor_pred'] = int(link.sum())
            stats['drive'] = round(float(np.linalg.norm(motion[:2])), 2)
        rows.append(dict(index=int(entry['index']), offset=int(i-start), frame=int(frame),
                         phase=phase, **stats))
    return rows


if __name__ == '__main__':
    foundation()
    out = {k: Counter() for k in phases(None)+['blackout','one_second','recovery','first6','last10']}
    with mp.get_context('fork').Pool(10) as pool:
        rows = [r for seq in pool.imap(diagnose, v4.records(3)) for r in seq]
    for r in rows:
        for k in phases(r['phase']):
            out[k].update({n:x for n,x in r.items() if n not in ('phase','frame','offset','index')})
    for k, s in out.items():
        m = read(BASE/'held.json')['groups'][k]['full']
        assert (s['correct'], s['tp'], s['edges'], s['competing']+s['lost']) == (
            m['true_edges'], m['tp'], m['target_edges'], m['switches']), (k, s, m)
        print(k, dict(s))
    atomic_json(OUT/'diagnosis.json', dict(groups=out, rows=rows))
