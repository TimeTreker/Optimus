"""Fix operating point on split 2. Evaluate split 3 and export all paired clips."""
from collections import Counter, defaultdict
import json
import multiprocessing as mp
from pathlib import Path
import shutil

import numpy as np
import torch

from audit_metis_v2 import V11
from cache_topology_v11 import data, ARCH
from decode_metis_v2 import restore, infer, decode, Identity
from score_metis_v2 import measure, report, phases, cm, graph
from topology_v5_data import OUT, read, atomic_json, digest

WEB = OUT/'viewer'
OPTIONS = {'geometry': (None, 1.), 'overlap': (0., 1.),
           **{f'{k}-{e}': (k/100., e/100.) for k in (0, 12, 25, 40) for e in (80, 94, 100)}}
MODES = ('full', 'noSD', 'noHistory', 'wrong')


def dump_clip(name, rows):
    dst = WEB/(name+'.json')
    tmp = dst.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows, separators=(',', ':'), allow_nan=False))
    tmp.replace(dst)


def paired_task(task):
    idx, dev, detailed = task
    totals = defaultdict(Counter)
    rows = []
    key = ('compare-' if detailed else 'held-')+str(idx)
    for block in (False, True):
        path = OUT/'features'/(str(idx)+('-block' if block else '')+'.npz')
        if not path.exists():
            assert block
            continue
        with np.load(path) as r:
            x, q, p, off, ptr, frames = (r[n] for n in ('x', 'q', 'pairs', 'offsets', 'ptr', 'ids'))
        p = p[:, :3].astype('i8')
        predictions = {name: infer(net, x, q, p, name) for name in (['full'] if dev else MODES)}
        ids = defaultdict(Identity)
        before = {}
        for j, index in enumerate(frames):
            a, b = off[j:j+2]
            u, v = ptr[j:j+2]
            points = q[a:b]
            pair = p[u:v].copy()
            pair[:, :2] -= a
            raw = np.zeros((len(points), len(points)), bool)
            raw[pair[:, 0], pair[:, 1]] = pair[:, 2]
            outputs = dict(base=(points, raw, None))
            for name, (center, obj, confidence) in predictions.items():
                result = (center[a:b], obj[a:b], confidence[u:v])
                if dev:
                    for opt, param in OPTIONS.items():
                        outputs[opt] = decode(points, pair, result, *param)
                else:
                    outputs[name] = decode(points, pair, result, *selected)
                    if name == 'full':
                        outputs['geometry'] = decode(points, pair, result, None, 1.)
                        if detailed:
                            outputs['dedup'] = decode(points, pair, result, 0., 1.)
                            outputs['edge'] = decode(points, pair, result, None, .5)
            pose = poses[index]
            # Targets and images enter only the scorer/exporter below.
            n = int(count[index])
            ref = geometry[index, :n].astype('f4')
            y = ref[:, 0]
            known, edge = links[index, :, :n, :n].astype(bool)
            family = phases(j if block else None)
            record = {}
            for name, (line, adj, _) in outputs.items():
                track = np.arange(len(line)) if dev else ids[name].publish(line, pose)
                cnt, old = measure(line, adj, track, y, known, edge, before.get(name), pose)
                if not dev:
                    before[name] = old
                for group in family:
                    totals[group, name].update(cnt)
                if not dev and name in ('base', 'full', 'dedup', 'edge'):
                    record[name] = graph(line, adj, track, cnt)
            if dev:
                continue
            if block:
                assert rows[30+j]['frame'] == int(frame[index])
                rows[30+j]['blocked']['30'] = record
            else:
                photo = Path(inventory[idx]['directory'])/'front'/f'{int(frame[index]):08d}.jpg'
                dest = f'held-{idx}-{j}.jpg'
                if not detailed:
                    shutil.copyfile(photo, WEB/dest)
                else:
                    assert (WEB/dest).is_file()
                record.update(frame=int(frame[index]), image=dest, blocked={}, ref=cm(y),
                              sides=cm(ref[:, 1:3]), roads=[])
                rows.append(record)
    if not dev:
        dump_clip(key, rows)
    return totals, key, len(rows)


def collect(dev, detailed=False):
    global selected
    entries = read(OUT/'split.json')['routes']
    tasks = [(i, dev, detailed) for i, r in enumerate(entries) if r['split'] == (2 if dev else 3)]
    if not dev:
        selected = read(OUT/'selection.json')['params']
    total = defaultdict(Counter)
    clips, by_route = [], []
    with mp.get_context('fork').Pool(12) as pool:
        for counts, name, length in pool.imap(paired_task, tasks):
            for pair, c in counts.items():
                total[pair].update(c)
            if not dev:
                clips.append(dict(name=name, length=length, route=entries[int(name.split('-')[1])]['route']))
                by_route.append([counts['auto', k] for k in ('base', 'full')])
    groups = {}
    for (group, variant), c in total.items():
        groups.setdefault(group, {})[variant] = report(c)
    return groups, clips, by_route


def choose(groups):
    # Reward precision and recall together. Guard half-metre and topology coverage.
    def merit(r):
        return r['f1'] + r['half']/max(1, r['target_lanes']) + .7*r['successor_recall']+.4*r['edge_precision']
    base = groups['auto']['base']
    def passes(m):
        r = groups['auto'][m]
        return (r['half'] >= base['half'] and r['tp'] >= base['tp'] and
                r['true_edges'] >= base['true_edges'] and r['edge_precision'] >= base['edge_precision']-.01)
    names = [k for k in OPTIONS if passes(k)]
    def objective(k):
        return sum(w*merit(groups[g][k]) for w, g in ((.7, 'auto'), (.15, 'blackout'), (.15, 'recovery')))
    name = max(names or OPTIONS, key=objective)
    return dict(name=name, params=OPTIONS[name], eligible=names, score=objective(name))


def evaluate(detailed=False):
    global net, count, geometry, links, frame, poses, inventory
    torch.set_num_threads(1)
    net = restore()
    count, geometry, links, frame = map(data, ('lane_count', 'lane_geometry', 'lane_links', 'frame'))
    poses = np.load(OUT/'poses.npy')
    inventory = read(ARCH/'inventory.json')['routes']
    selection = OUT/'selection.json'
    if not selection.exists():
        dev, _, _ = collect(True)
        choice = choose(dev)
        print('frozen validation choice', choice)
        atomic_json(selection, dict(groups=dev, checkpoint=digest(OUT/'best.pt'), **choice))
    assert read(selection)['checkpoint'] == digest(OUT/'best.pt')
    groups, clips, by_route = collect(False, detailed)
    prev = read(V11/'held.json')
    baseline = groups['auto']['base']
    assert all(baseline[k] == v for k, v in prev['baseline'].items()), baseline
    print('held', groups['auto']['full'])
    if detailed:
        original = read(OUT/'held.json')
        for g, results in original['groups'].items():
            assert all(groups[g][k] == r for k, r in results.items())
    dst = OUT/('held-detail.json' if detailed else 'held.json')
    atomic_json(dst, dict(groups=groups, clips=clips, v11=prev['v11'], by_route=by_route,
                          selection=digest(selection)))


if __name__ == '__main__':
    evaluate(detailed=True)
