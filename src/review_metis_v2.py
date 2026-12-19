"""Replay V2 on the original V1 predictions, including both causal blackout forks."""
from collections import defaultdict, Counter
import copy
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

import metis_experiment as experiment
import replay_metis_map as v1
from audit_metis_v2 import V1
from decode_metis_v2 import candidates, restore, infer, decode, Identity
from evaluate_metis_v2 import dump_clip, WEB
from metis_v2 import Roads, TrackBank, tokens
from score_metis_v2 import measure, report, phases, graph, cm
from topology_v5_data import OUT, atomic_json, digest, read, Targets


class Branch:
    def __init__(self, initial=None):
        self.prev = {}
        self.bank = TrackBank()
        self.publish = defaultdict(Identity)
        if initial is None:
            self.states = v1.streams()
            self.loc = v1.MapLocation(v1.data.nav, v1.data.version)
        else:
            self.states = v1.streams(True)
            for k, stream in self.states.items():
                stream.latest = initial.states[k].latest
            self.loc = v1.MapLocation(v1.data.nav, v1.data.version)
            for key in ('last', 'submitted', 'correction'):
                setattr(self.loc, key, copy.deepcopy(getattr(initial.loc, key)))
            for key in ('filter', 'last'):
                setattr(self.loc.matcher, key, copy.deepcopy(getattr(initial.loc.matcher, key)))
            self.bank = copy.deepcopy(initial.bank)
            self.publish = copy.deepcopy(initial.publish)

    def step(self, i, pose, phase, counts):
        snaps, reads = v1.advance(i, self.states, self.loc, phase)
        snap = snaps['full']
        lanes = snap.graph['lanes']
        indexes = {k['id']: z for z, k in enumerate(lanes)}
        raw = np.zeros((len(lanes), len(lanes)), bool)
        for link in snap.graph['successors']:
            raw[indexes[link['from']], indexes[link['to']]] = True
        q = np.asarray([v['center'] for v in lanes], 'f4').reshape(-1, 12, 2)
        conf = np.asarray([v['confidence'] for v in lanes], 'f4')
        age = (phase+1)/10. if phase is not None and phase < 20 else 0.
        recovery = (36-phase)/16. if phase is not None and phase >= 20 else 0.
        bev = None if age else v1.data.shared[i, 24:]
        x, _ = tokens(self.bank, roads, q, conf, raw, pose, bev, age, recovery)
        if age > 1.5:
            self.bank = TrackBank()
            assert not len(q)
        p = candidates(q, raw)
        pred = infer(net, x, q, p)
        views = dict(base=(q, raw, np.arange(len(q))), full=decode(q, p, pred, *params),
                     geometry=decode(q, p, pred, None, 1.),
                     dedup=decode(q, p, pred, 0., 1.), edge=decode(q, p, pred, None, .5))
        # No output from the V2 readout is submitted as a measurement or localization fix.
        target = targets(i)
        y = target['center'].numpy()
        known, edge = (target[k].numpy().astype(bool) for k in ('known', 'edges'))
        sides = v1.sides(snap)
        row = {}
        for name, (line, adjacency, indices) in views.items():
            ids = self.publish[name].publish(line, pose)
            cnt, prev = measure(line, adjacency, ids, y, known, edge & known, self.prev.get(name), pose)
            self.prev[name] = prev
            for g in phases(phase):
                counts[g, name].update(cnt)
            if name != 'geometry':
                row[name] = graph(line, adjacency, ids, cnt, [sides[k] for k in indices])
                row[name]['queries'] = [int(lanes[k]['id']) for k in indices]
        row['roads'] = [v1.cm(r['points']) for r in snap.roads]
        if phase is None:
            row.update(frame=v1.data.rows[i]['frame'], blocked={}, image=f'old-{i}.jpg', ref=cm(y),
                       sides=cm(np.stack([target[k].numpy() for k in ('left', 'right')], 1)))
        return row


@torch.inference_mode()
def clip(c):
    main = Branch()
    branches = {}
    counts = defaultdict(Counter)
    rows = []
    x = y = yaw = 0.
    for j in range(100):
        i = c*100+j
        if j:
            dt, dx, dy, theta = v1.data.steps[i]
            x += np.cos(yaw)*dx-np.sin(yaw)*dy
            y += np.sin(yaw)*dx+np.cos(yaw)*dy
            yaw += theta
        pose = np.array([j/10., *v1.data.poses[i], x, y, yaw])
        if j in (30, 60):
            branches[j] = Branch(main)
        row = main.step(i, pose, None, counts)
        for start, branch in branches.items():
            if j-start < 36:
                row['blocked'][str(start)] = branch.step(i, pose, j-start, counts)
        rows.append(row)
        shutil.copyfile(V1/'viewer'/f'{i}.jpg', WEB/row['image'])
    dump_clip('old-'+str(c), rows)
    return counts


def replay():
    global targets, roads, net, params
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    experiment.OUT = V1
    v1.data = experiment.Cache()
    v1.fusion = v1.data.load()
    targets, roads, net = Targets(), Roads(experiment.OSM), restore()
    choice = read(OUT/'selection.json')
    assert choice['checkpoint'] == digest(OUT/'best.pt')
    params = choice['params']
    first = clip(0)
    old = read(V1/'viewer'/'clip-0.json')
    new = read(WEB/'old-0.json')
    assert all(a['scores']['full'] == b['base']['counts'][:3] for a, b in zip(old, new, strict=True))
    print('clip 0 reproduced', first['auto', 'base'])
    total = defaultdict(Counter, first)
    with mp.get_context('fork').Pool(12) as pool:
        for n, result in enumerate(pool.imap(clip, range(1, 50)), 2):
            for key, cnt in result.items():
                total[key].update(cnt)
            if n % 10 == 0:
                print('reproduced', n)
    groups = {}
    for (g, name), cnt in total.items():
        groups.setdefault(g, {})[name] = report(cnt)
    reference = read(V1/'metrics.json')['groups']
    for g in groups:
        for k in ('tp', 'half', 'true_edges', 'pred', 'target_lanes', 'target_edges'):
            assert groups[g]['base'][k] == reference[g]['full'][k], (g, k, groups[g]['base'][k])
    print('original 5k', groups['auto']['full'])
    clips = [dict(name=f'old-{c}', length=100, route=f'原片 {c+1:02d}') for c in range(50)]
    atomic_json(OUT/'original.json', dict(groups=groups, clips=clips, selection=digest(OUT/'selection.json')))


def web():
    held, old = (read(OUT/f'{k}.json') for k in ('held-detail', 'original'))
    assert held['selection'] == old['selection'] == digest(OUT/'selection.json')
    selection = read(OUT/'selection.json')
    for item in (held, old):
        for c in item['clips']:
            events = {k: [] for k in ('full', 'dedup', 'edge')}
            for j, row in enumerate(read(WEB/(c['name']+'.json'))):
                for arm, frame in [('auto', row), *row['blocked'].items()]:
                    a = np.asarray(frame['base']['counts'])
                    for k, records in events.items():
                        b = np.asarray(frame[k]['counts'])
                        if (a != b).any():
                            records.append([j, arm, *(b-a).tolist()])
            c['events'] = events
    info = dict(held=held, old=old, chosen=selection['params'], v11=held['v11'])
    if (OUT/'uncertainty.json').is_file():
        info['ci'] = read(OUT/'uncertainty.json')['result']
    dump_clip('metrics', info)
    shutil.copyfile(Path(__file__).with_name('metis_v2.html'), WEB/'index.html')


if __name__ == '__main__':
    if 'web' not in sys.argv:
        replay()
    if Path(__file__).with_name('metis_v2.html').exists() and (OUT/'held-detail.json').exists():
        web()
