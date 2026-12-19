"""Compare frozen V2 with continued V3 on identical inputs. No target enters a prediction."""
from collections import Counter, defaultdict
import multiprocessing as mp
from pathlib import Path
import shutil

import numpy as np
import torch

import metis_experiment as experiment
import replay_metis_map as original
from audit_metis_v2 import V1
from cache_topology_v11 import data
from decode_metis_v2 import candidates, decode, infer, Identity
from evaluate_metis_v2 import dump_clip
from extend_metis_v3 import PARENT
from metis_v2 import Roads, tokens
from prepare_metis_v2 import OSM
from review_metis_v2 import Branch
from score_metis_v2 import measure, report, phases, graph, cm
from topology_v5_data import OUT, atomic_json, digest, read, Targets
from train_metis_v2 import WEB
from train_metis_v3 import load_checkpoint
from window_metis_v3 import crop_history

ARMS = ('base', 'full', 'window', 'priorWindow', 'dedup')


def load():
    global previous_net, current_net
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    checkpoint = read(OUT/'trained.json')
    previous_net = load_checkpoint(PARENT/'best.pt', checkpoint['config']['parent']).eval()
    current_net = load_checkpoint(OUT/'best.pt', checkpoint['sha256']).eval()
    assert checkpoint['selected'] in range(9, 19)
    assert read(PARENT/'selection.json')['params'] == [None, 1.]
    return checkpoint


def variants(q, pair, first, second, age):
    old, links, keep = decode(q, pair, first, None, 1.)
    line, adj, full = decode(q, pair, second, None, 1.)
    assert np.array_equal(links, adj)
    return dict(base=(old, links, keep), full=(line, adj, full),
                window=(crop_history(line, adj, age), adj, full),
                priorWindow=(crop_history(old, links, age), links, keep),
                dedup=decode(q, pair, second, 0., 1.))


class Scores:
    def __init__(self):
        self.ids = defaultdict(Identity)
        self.old = {}
        self.total = defaultdict(Counter)

    def update(self, predictions, pose, phase, target, show=True, sides=None, queries=None):
        ref, known, positive = target
        row = {}
        for k, (line, adj, keep) in predictions.items():
            track = self.ids[k].publish(line, pose)
            cnt, last = measure(line, adj, track, ref, known, positive, self.old.get(k), pose)
            self.old[k] = last
            for g in phases(phase):
                self.total[g, k].update(cnt)
            if show:
                row[k] = graph(line, adj, track, cnt, [sides[j] for j in keep] if sides else None)
                if queries is not None:
                    row[k]['queries'] = [queries[j] for j in keep]
        return row


def add(total, partial):
    for k, v in partial.items():
        total[k].update(v)


def summarize(counts):
    out = {}
    for (g, k), v in counts.items():
        out.setdefault(g, {})[k] = report(v)
    for g in ('auto', 'first6', 'last10', 'recovery'):
        for field in ('pred', 'tp', 'half', 'true_edges'):
            assert out[g]['full'][field] == out[g]['window'][field]
            assert out[g]['base'][field] == out[g]['priorWindow'][field]
    return out


def compare_parent(groups, prior):
    for g, values in groups.items():
        for k, v in prior[g]['full'].items():
            assert values['base'][k] == v, (g, k, v, values['base'][k])


def held_task(task):
    idx, dev = task
    key = 'path-'+str(idx)
    rows, counts = [], defaultdict(Counter)
    for block in (False, True):
        state = Scores()
        path = PARENT/'features'/(str(idx)+('-block' if block else '')+'.npz')
        if not path.exists():
            assert block
            continue
        with np.load(path) as r:
            x, q, p, offset, ptr, frames = (r[n] for n in ('x', 'q', 'pairs', 'offsets', 'ptr', 'ids'))
        p = p[:, :3].astype('i8')
        estimates = [infer(net, x, q, p) for net in (previous_net, current_net)]
        for j, index in enumerate(frames):
            a, b = offset[j:j+2]
            u, v = ptr[j:j+2]
            pair = p[u:v].copy()
            pair[:, :2] -= a
            sliced = [(lines[a:b], obj[a:b], scores[u:v]) for lines, obj, scores in estimates]
            age = (j+1)/10. if block and j < 20 else 0.
            outputs = variants(q[a:b], pair, *sliced, age)
            n = int(count[index])
            ref = geometry[index, :n].astype('f4')
            known, edge = links[index, :, :n, :n].astype(bool)
            row = state.update(outputs, poses[index], j if block else None,
                               (ref[:, 0], known, known & edge), show=not dev)
            if dev:
                continue
            if block:
                assert rows[30+j]['frame'] == int(frame[index])
                rows[30+j]['blocked']['30'] = row
            else:
                image = f'held-{idx}-{j}.jpg'
                shutil.copyfile(PARENT/'viewer'/image, WEB/image)
                row.update(frame=int(frame[index]), image=image, blocked={}, ref=cm(ref[:, 0]),
                           sides=cm(ref[:, 1:3]), roads=[])
                rows.append(row)
        add(counts, state.total)
    if not dev:
        dump_clip(key, rows)
    return counts, key, len(rows)


def collect(dev):
    entries = read(PARENT/'split.json')['routes']
    tasks = [(i, dev) for i, r in enumerate(entries) if r['split'] == (2 if dev else 3)]
    total, clips, by_route = defaultdict(Counter), [], []
    with mp.get_context('fork').Pool(12) as pool:
        for (i, _), (cnt, name, length) in zip(tasks, pool.imap(held_task, tasks), strict=True):
            add(total, cnt)
            if not dev:
                clips.append(dict(name=name, length=length, route=entries[i]['route']))
                by_route.append([cnt['auto', k] for k in ('base', 'full')])
    return dict(groups=summarize(total), clips=clips, by_route=by_route)


def evaluate():
    global count, geometry, links, frame, poses
    checkpoint = load()
    count, geometry, links, frame = map(data, ('lane_count', 'lane_geometry', 'lane_links', 'frame'))
    poses = np.load(PARENT/'poses.npy')
    dev = collect(True)
    old = read(PARENT/'selection.json')['groups']
    for g, values in dev['groups'].items():
        for k in ('tp', 'pred', 'half', 'true_edges', 'target_edges', 'target_lanes'):
            assert values['base'][k] == old[g]['geometry'][k]
    # Select the weights on loss only. Cropping and suppression remain separate comparisons.
    atomic_json(OUT/'selection.json', dict(epoch=checkpoint['selected'], sha=checkpoint['sha256'],
                                           primary='full', groups=dev['groups']))
    print('validation', dev['groups']['auto']['full'])
    result = collect(False)
    compare_parent(result['groups'], read(PARENT/'held-detail.json')['groups'])
    result['selection'] = digest(OUT/'selection.json')
    atomic_json(OUT/'held.json', result)
    print('held', result['groups']['auto']['full'])
    from diagnose_metis_v2 import uncertainty
    uncertainty()


def legacy_step(stream, state, i, pose, t):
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
    views = variants(q, p, infer(previous_net, x, q, p), infer(current_net, x, q, p), age)
    target = targets(i)
    known, edge = (target[k].numpy().astype(bool) for k in ('known', 'edges'))
    ref = target['center'].numpy()
    row = state.update(views, pose, t, (ref, known, known & edge),
                       sides=original.sides(snap), queries=queries)
    row['roads'] = [original.cm(r['points']) for r in snap.roads]
    if t is None:
        row.update(frame=original.data.rows[i]['frame'], blocked={}, image=f'old-{i}.jpg', ref=cm(ref),
                   sides=cm(np.stack([target[k].numpy() for k in ('left', 'right')], 1)))
    return row


@torch.inference_mode()
def clip(c):
    main, score = Branch(), Scores()
    trials, rows = {}, []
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
            trials[j] = Branch(main), Scores()
        row = legacy_step(main, score, i, pose, None)
        for start, (stream, trial) in trials.items():
            if j-start < 36:
                row['blocked'][str(start)] = legacy_step(stream, trial, i, pose, j-start)
        rows.append(row)
        shutil.copyfile(V1/'viewer'/f'{i}.jpg', WEB/row['image'])
    for _, trial in trials.values():
        add(score.total, trial.total)
    dump_clip('old-'+str(c), rows)
    return score.total


def replay():
    global targets, roads
    checkpoint = load()
    assert read(OUT/'selection.json')['sha'] == checkpoint['sha256']
    experiment.OUT = V1
    original.data = experiment.Cache()
    original.fusion = original.data.load()
    targets = Targets()
    roads = Roads(OSM)
    counts = defaultdict(Counter)
    with mp.get_context('fork').Pool(12) as pool:
        for n, chunk in enumerate(pool.imap(clip, range(50)), 1):
            add(counts, chunk)
            if n % 10 == 0:
                print('replayed', n, '/ 50')
    groups = summarize(counts)
    compare_parent(groups, read(PARENT/'original.json')['groups'])
    clips = [dict(name=f'old-{c}', length=100, route=f'原片 {c+1:02d}') for c in range(50)]
    atomic_json(OUT/'original.json', dict(groups=groups, clips=clips, selection=digest(OUT/'selection.json')))
    print('5k', groups['auto']['full'])


def web():
    old, held = (read(OUT/(n+'.json')) for n in ('original', 'held'))
    assert old['selection'] == held['selection'] == digest(OUT/'selection.json')
    for item in (held, old):
        for c in item['clips']:
            events = {k: [] for k in ARMS if k != 'base'}
            rows = read(WEB/(c['name']+'.json'))
            assert len(rows) == c['length']
            for j, row in enumerate(rows):
                assert (WEB/row['image']).stat().st_size > 0
                for branch, frame in [('auto', row), *row['blocked'].items()]:
                    a = np.asarray(frame['base']['counts'])
                    for name, changes in events.items():
                        b = np.asarray(frame[name]['counts'])
                        if (a != b).any():
                            changes.append([j, branch, *(b-a).tolist()])
            c['events'] = events
    info = dict(old=old, held=held, ci=read(OUT/'uncertainty.json')['result'],
                validation=read(OUT/'selection.json')['groups'])
    if (WEB/'validation.json').is_file():
        epochs = read(WEB/'validation.json')
        chosen = read(OUT/'selection.json')
        row = next(x for x in epochs if x['epoch'] == chosen['epoch'])
        assert row['sha'] == chosen['sha']
        for g, metric in row['groups'].items():
            assert all(chosen['groups'][g]['full'][k] == v for k, v in metric.items())
        info['epochs'] = epochs
    tmp = WEB/'index.tmp'
    shutil.copyfile(Path(__file__).with_name('metis_v3.html'), tmp)
    dump_clip('metrics', info)
    tmp.replace(WEB/'index.html')
    print('clips verified', len(old['clips']), len(held['clips']))


@torch.inference_mode()
def spot():
    """Re-evaluate frame 8122 before the viewer rounds coordinates to centimetres."""
    from scipy.optimize import linear_sum_assignment
    load()
    experiment.OUT = V1
    original.data = experiment.Cache()
    original.fusion = original.data.load()
    roads_local = Roads(OSM)
    stream = Branch()
    x = y = yaw = 0.
    for i in range(71):
        if i:
            _, dx, dy, angle = original.data.steps[i]
            x += np.cos(yaw)*dx-np.sin(yaw)*dy
            y += np.sin(yaw)*dx+np.cos(yaw)*dy
            yaw += angle
        pose = np.array([i/10., *original.data.poses[i], x, y, yaw])
        snaps, _ = original.advance(i, stream.states, stream.loc)
        lanes = snaps['full'].graph['lanes']
        ids = {v['id']: k for k, v in enumerate(lanes)}
        adj = np.zeros((len(lanes), len(lanes)), bool)
        for link in snaps['full'].graph['successors']:
            adj[ids[link['from']], ids[link['to']]] = True
        q = np.asarray([v['center'] for v in lanes], 'f4').reshape(-1, 12, 2)
        conf = np.asarray([v['confidence'] for v in lanes], 'f4')
        features, _ = tokens(stream.bank, roads_local, q, conf, adj, pose, original.data.shared[i, 24:])
    assert original.data.rows[i]['frame'] == 8122
    p = candidates(q, adj)
    out = variants(q, p, infer(previous_net, features, q, p), infer(current_net, features, q, p), 0.)
    ref = Targets()(i)['center'].numpy()
    viewer = read(WEB/'old-0.json')[i]
    detail = {}
    for mode in ('base', 'full'):
        line = out[mode][0]
        assert cm(line) == viewer[mode]['p']
        d = np.linalg.norm(line.astype('f8')[:, None]-ref[None], axis=-1).mean(-1)
        a, b = linear_sum_assignment(d)
        assert int((d[a, b] <= .5).sum()) == viewer[mode]['counts'][1]
        detail[mode] = [dict(query=int(lanes[j]['id']), ref=int(k), error=float(d[j, k]))
                        for j, k in zip(a, b) if d[j, k] <= 1.]
    print(detail)
    atomic_json(OUT/'frame-8122.json', detail)


if __name__ == '__main__':
    spot()
