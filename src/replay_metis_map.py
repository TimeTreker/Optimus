"""Paired map-only replay. Forks copy a common read-only sensor cache, never a future map."""
from collections import Counter, defaultdict
import copy
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from audit_topology_v5 import cm, score, report, match
from metis_experiment import Cache, fit
from metis_location import MapLocation
from metis_map import MetisMap
from metis_sensors import graph_logits
from prepare_fusion5k import atomic_json, digest, read
from topology_v5_data import OUT, Targets

ARMS = ('base', 'current', 'history', 'sd', 'direct', 'full')
WEB = OUT / 'viewer'


def streams(block=False):
    if block:
        return dict(base=MetisMap(sd=False, feedback=False), full=MetisMap())
    return dict(base=MetisMap(sd=False, feedback=False), current=MetisMap(history=False, sd=False),
                history=MetisMap(sd=False), sd=MetisMap(history=False), direct=MetisMap(feedback=False),
                full=MetisMap())


def display(graph):
    return dict(p=[cm(v['center']) for v in graph['lanes']],
                ids=[v['id'] for v in graph['lanes']],
                valid=[np.asarray(v['valid'], int).tolist() if 'valid' in v else None for v in graph['lanes']],
                links=[[e['from'], e['to']] for e in graph['successors']])


def record(snapshot):
    return dict(p=[[cm(v['center']), v.get('track_id')] for v in snapshot.graph['lanes']],
                ids=[v['id'] for v in snapshot.graph['lanes']],
                links=[[e['from'], e['to']] for e in snapshot.graph['successors']])


def features(i, cold):
    x, detail = data.batch([i])
    if not cold:
        return x, detail
    # At re-entry the old image of the usual pair would be inside the outage.
    # Re-create cold start from only the current halves, exactly as in sensor_features.
    a = x[:, 24:][:, None].expand(-1, 2, -1, -1, -1)
    b = detail[:, :12][:, None].expand(-1, 2, -1, -1, -1)
    return data.scene.encoder.align_bev_history(a, b, torch.zeros(1, 3),
                                                 use_odometry_prior=data.scene.prior)


def advance(i, states, locator, phase=None):
    f, roads = data.frame(i, locator)
    if phase is not None and phase < 20:
        snaps = {k: m.coast(f, roads) for k, m in states.items()}
        locator.correct(snaps['full'])
        assert not any(s.sensor_view['lanes'] for s in snaps.values())
        if phase >= 15:
            assert not any(s.graph['lanes'] for s in snaps.values())
        return snaps, None
    reads = {k: m.read(f, data.raw[i], data.field[i], roads) for k, m in states.items()}
    layers = torch.from_numpy(np.stack([r.layers for r in reads.values()]))
    layers[0].zero_()
    x, detail = features(i, phase is not None and phase < 24)
    shared = fusion(x.expand(len(layers), -1, -1, -1), layers)
    assert torch.equal(shared[0], x[0])
    g = graph_logits(data.scene, shared, detail.expand(len(layers), -1, -1, -1))
    snaps = {}
    for j, (k, r) in enumerate(reads.items()):
        assert r.sensor_view['lanes'] == reads['base'].sensor_view['lanes']
        assert r.sensor_view['successors'] == reads['base'].sensor_view['successors']
        assert np.array_equal(r.sensor_view['surface'], reads['base'].sensor_view['surface'])
        snaps[k] = states[k].publish(r, data.scene.traffic.graph.decode(g, j))
    locator.correct(snaps['full'])
    return snaps, reads


def measure(snaps, target, groups, counts):
    out = {}
    for key, snap in snaps.items():
        cnt, _, _ = score(snap.graph, target, False)
        for group in groups:
            counts[group, key].update(cnt)
        out[key] = [int(cnt[k]) for k in ('matched_lanes', 'half', 'true_edges')]
    return out


def sides(snapshot):
    # Edges use ego coordinates, not a fixed offset from the prediction. A coasted track
    # deliberately exposes no predicted boundaries without an independent observation.
    return [[cm(v['left']), cm(v['right'])] if 'left' in v and 'right' in v else None
            for v in snapshot.graph['lanes']]


def lateral(path):
    """Intersect an ordered polyline with x=0. Keep the lateral coordinate signed."""
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        if min(x0, x1) <= 0 <= max(x0, x1) and abs(x1-x0) > 1e-6:
            return round(float(y0-x0*(y1-y0)/(x1-x0)), 5)
    return None


def section(target):
    paths = zip(target['center'].numpy(), target['left'].numpy(), target['right'].numpy())
    result = []
    for k, (p, a, b) in enumerate(paths):
        center, left, right = map(lateral, (p, a, b))
        if None not in (center, left, right) and min(left, right) <= 0 <= max(left, right):
            result.append(dict(index=k, center=center, sides=sorted([left, right])))
    return result


@torch.inference_mode()
def clip(c, *, overlay_only=False):
    states = streams()
    locator = MapLocation(data.nav, data.version)
    counts, active = defaultdict(Counter), Counter()
    rows, events, overlays = [], [], []
    branches = {}
    for j in range(100):
        i = c * 100 + j
        if j in (30, 60):
            # Both blackout trials fork the uninterrupted run before their first blocked frame.
            alternate = streams(True)
            for key in alternate:
                alternate[key].latest = states[key].latest
            fork = MapLocation(data.nav, data.version)
            fork.last = locator.last
            fork.submitted = locator.submitted
            fork.correction = copy.deepcopy(locator.correction)
            fork.matcher.filter = copy.deepcopy(locator.matcher.filter)
            fork.matcher.last = copy.deepcopy(locator.matcher.last)
            branches[j] = (alternate, fork)
        snaps, reads = advance(i, states, locator)
        r = reads['full']
        active['different_history'] += int(not np.array_equal(r.layers[1], reads['direct'].layers[1]))
        for name, layer in zip(('current', 'history', 'sd'), r.layers):
            active[name] += int(layer.any())
        active['current_lanes'] += len(r.evidence['lanes'])
        active['location_lanes'] += len(r.sensor_view['lanes'])
        target = targets(i)
        scores = measure(snaps, target, ['auto'], counts)
        gains = np.subtract(scores['full'], scores['base']).tolist()
        row = dict(frame=data.rows[i]['frame'], ref=cm(target['center'].numpy()), scores=scores,
                   delta=gains, base=record(snaps['base']), full=record(snaps['full']),
                   current=display(r.evidence), history=display(r.history),
                   location=display(r.sensor_view), roads=[[cm(v['points']), v['trust']] for v in r.roads],
                   blocked={})
        if any(gains):
            events.append(dict(clip=c, at=j, delta=gains))
        borders = dict(ref=[[cm(a), cm(b)] for a, b in zip(target['left'].numpy(), target['right'].numpy())],
                       section=section(target), base=sides(snaps['base']), full=sides(snaps['full']), blocked={})
        for start, (branch, loc) in branches.items():
            phase = j-start
            if phase >= 36:
                continue
            b, _ = advance(i, branch, loc, phase)
            groups = ['blackout'] if phase < 20 else ['first6' if phase < 26 else 'last10', 'recovery']
            if phase == 9:
                groups.append('one_second')
            borders['blocked'][str(start)] = dict(base=sides(b['base']), full=sides(b['full']))
            row['blocked'][str(start)] = dict(scores=measure(b, target, groups, counts),
                                        base=record(b['base']), full=record(b['full']))
        rows.append(row)
        overlays.append(borders)
        if overlay_only:
            continue
        photo = Path(data.rows[i]['folder']) / data.rows[i]['files']['front']
        shutil.copyfile(photo, WEB/f'{i}.jpg')
    if overlay_only:
        original = read(WEB/f'clip-{c}.json')
        assert rows == original, f'centerline mismatch against published replay {c}'
    else:
        atomic_json(WEB/f'clip-{c}.json', rows)
    tmp = WEB/f'boundaries-{c}.tmp'
    tmp.write_text(json.dumps(overlays, separators=(',', ':'), allow_nan=False))
    tmp.replace(WEB/f'boundaries-{c}.json')
    return counts, active, events


def replay(pilot):
    global data, targets, fusion, WEB
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    data = Cache()
    fusion, targets = data.load(), Targets()
    if pilot:
        WEB = OUT / 'pilot-replay'
    elif not (OUT / 'pilot-replay' / 'passed.json').exists():
        raise ValueError('run replay --smoke first')
    WEB.mkdir(exist_ok=True)
    if (OUT/'metrics.json').exists():
        raise FileExistsError('select a fresh run')
    if pilot:
        counts, active, _ = clip(0)
        assert counts['auto', 'full']['frames'] == 100
        assert counts['blackout', 'full']['frames'] == 40
        assert active['different_history'] > 0
        atomic_json(WEB/'passed.json', dict(active))
        print('pilot OK', active)
        return
    sums, active, events = defaultdict(Counter), Counter(), []
    start = time.monotonic()
    with mp.get_context('fork').Pool(10) as pool:
        for i, (counts, log, changes) in enumerate(pool.imap(clip, range(50))):
            for pair, cnt in counts.items():
                sums[pair].update(cnt)
            active.update(log)
            events += changes
            if (i+1) % 5 == 0:
                print('clips', i+1, 'of 50', round(time.monotonic()-start, 1), 's')
    groups = defaultdict(dict)
    for (group, key), cnt in sums.items():
        groups[group][key] = report(cnt)
    for group, n in dict(auto=5000, blackout=2000, one_second=100, first6=600, last10=1000, recovery=1600).items():
        assert all(item['frames'] == n for item in groups[group].values())
    assert tuple(groups['auto']) == ARMS and active['different_history'] > 0
    summary = dict(groups=groups, activity=dict(active), checkpoint=digest(OUT/'fusion.pt'),
                   gains=sum(e['delta'][1] > 0 for e in events), losses=sum(e['delta'][1] < 0 for e in events))
    atomic_json(OUT/'metrics.json', summary)
    atomic_json(WEB/'events.json', events)
    print(json.dumps(summary['activity']))
    for g, arms in groups.items():
        print(g, {k: [round(a['f1']*100, 3), a['half'], round(a['successor_recall']*100, 3)]
                  for k, a in arms.items()})


def half_ids(graph, target):
    lanes = np.asarray([v['center'] for v in graph['lanes']], 'f8').reshape(-1, 12, 2)
    _, labels, distance = match(lanes, target['center'].numpy())
    return set(labels[distance <= .5].tolist())


@torch.inference_mode()
def edge_clip(c):
    states = streams()
    # Keep batch shape and ordering identical to the original replay.
    del states['direct']
    states['edge'] = MetisMap(edge_feedback=True)
    loc = MapLocation(data.nav, data.version)
    counts = defaultdict(Counter)
    active = Counter()
    events = []
    original = read(WEB/f'clip-{c}.json')
    for j in range(100):
        i = c*100 + j
        snaps, reads = advance(i, states, loc)
        target = targets(i)
        scores = measure({k: snaps[k] for k in ('base', 'full', 'edge')}, target, ['auto'], counts)
        for key in ('base', 'full'):
            assert scores[key] == original[j]['scores'][key], (i, key)
        changed = not np.array_equal(reads['full'].layers[1, 3:], reads['edge'].layers[1, 3:])
        active['different_edges'] += int(changed)
        active['modified_scores'] += sum(e['confidence'] != e['direct_score'] and e['age'] == 0.
                                         for e in snaps['edge'].tracks['successors'])
        base = half_ids(snaps['base'].graph, target)
        full = half_ids(snaps['full'].graph, target)
        assert len(full)-len(base) == original[j]['delta'][1]
        events.append(dict(gained=sorted(full-base), lost=sorted(base-full), scores=scores['edge'],
                           changed=changed))
    atomic_json(WEB/f'change-{c}.json', events)
    return counts, active


def edge_replay():
    global data, targets, fusion
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    data = Cache()
    fusion, targets = data.load(), Targets()
    assert digest(OUT/'fusion.pt') == read(OUT/'metrics.json')['checkpoint']
    assert (WEB/'clip-49.json').exists()
    sums, activity = defaultdict(Counter), Counter()
    with mp.get_context('fork').Pool(10) as pool:
        for i, (cnt, act) in enumerate(pool.imap(edge_clip, range(50))):
            for key, values in cnt.items():
                sums[key].update(values)
            activity.update(act)
            if (i+1) % 10 == 0:
                print('verified', i+1)
    reports = {k: report(v) for (_, k), v in sums.items()}
    assert all(reports[k]['frames'] == 5000 for k in reports)
    assert activity['different_edges'] > 0
    atomic_json(OUT/'edges.json', dict(scores=reports, activity={k: int(v) for k, v in activity.items()}))
    print(activity, {k: [v['tp'], v['half'], v['true_edges']] for k, v in reports.items()})


def borders_clip(c):
    clip(c, overlay_only=True)
    return c


def export_borders():
    global data, targets, fusion
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    data = Cache()
    fusion, targets = data.load(), Targets()
    assert digest(OUT/'fusion.pt') == read(OUT/'metrics.json')['checkpoint']
    with mp.get_context('fork').Pool(10) as pool:
        for c in pool.imap(borders_clip, range(50)):
            if (c+1) % 10 == 0:
                print('verified centerlines and exported left/right boundaries', c+1)


def review():
    for fn in ('metrics.json', 'fit.json', 'edges.json'):
        shutil.copyfile(OUT/fn, WEB/fn)
    shutil.copyfile('metis_map.html', WEB/'index.html')
    print('viewer ready', len(list(WEB.glob('*.jpg'))), 'camera frames')


if __name__ == '__main__':
    if sys.argv[1] == 'fit':
        fit('--smoke' in sys.argv)
    elif sys.argv[1] == 'stream':
        from metis_experiment import verify_stream
        verify_stream()
    elif sys.argv[1] == 'replay':
        replay('--smoke' in sys.argv)
    elif sys.argv[1] == 'edges':
        edge_replay()
    elif sys.argv[1] == 'borders':
        export_borders()
    elif sys.argv[1] == 'review':
        review()
