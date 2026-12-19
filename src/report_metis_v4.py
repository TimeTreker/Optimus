"""Development-only search and locked comparisons against the V3 readout."""
from collections import Counter, defaultdict
import multiprocessing as mp
import shutil
import sys
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from cache_topology_v11 import data
from decode_metis_v2 import infer, candidates
from evaluate_metis_v2 import dump_clip
from extend_metis_v3 import array, ROOT
from metis_map_v4 import LaneRefiner, features, predict
from prepare_metis_v4 import PARENT, V3, OUT, WEB, digest, read, atomic_json
from report_metis_v3 import Scores, add, compare_parent
from review_metis_v2 import Branch
from audit_metis_v2 import V1
from metis_v2 import Roads, tokens
from prepare_metis_v2 import OSM
from topology_v5_data import Targets
import replay_metis_map as original
import metis_experiment as experiment
from score_metis_v2 import phases, report, cm
from train_metis_v3 import load_checkpoint
from window_metis_v3 import crop_history

GAINS = (0., .5, 1., 1.4)
CUTS = (0., .005, .0125, .025, .05, .08, .12, .18, .24, .32)
ARMS = ('base', 'full', 'geometry', 'gate', 'crop')


def load(locked=True):
    global foundation, net, policy, archive, expert, poses, other_poses
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    meta = read(OUT/'trained.json')
    assert meta['audit'] == digest(OUT/'audit.json')
    foundation = load_checkpoint(V3/'best.pt', read(OUT/'audit.json')['summary']['sha']).eval()
    assert meta['sha256'] == digest(OUT/'best.pt')
    net = LaneRefiner()
    net.load_state_dict(torch.load(OUT/'best.pt', weights_only=True, map_location='cpu'))
    net.eval().requires_grad_(False)
    archive = tuple(map(data, ('lane_count','lane_geometry','lane_links','frame')))
    poses = np.load(PARENT/'poses.npy', mmap_mode='r')
    if locked:
        policy = read(OUT/'selection.json')
        assert policy['checkpoint'] == meta['sha256']
        expert = tuple(map(array, ('lane_count','lane_geometry','lane_links','frame')))
        other_poses = np.load(OUT/'reserve-poses.npy', mmap_mode='r')
    return meta


def predictions(x, q, p):
    result = infer(foundation, x, q, p)
    z, basis = features(x, q, p, result)
    corrected, quality = predict(net, z, basis, result[0])
    return result[0], corrected, quality


def blend(base, candidate, gain):
    if gain == 0.:
        return base
    if gain == 1.:
        return candidate
    return np.clip(base+gain*(candidate-base), [-8., -16.], [28., 16.]).astype('f4')


def ranking(quality, adjacency):
    # Protection increases when a neighbor is likely to be observed too.
    prob = np.maximum(quality[:, 1], quality[:, 3])
    if len(prob):
        neighbors = (adjacency | adjacency.T)*prob[None]
        prob = prob*(1.+.65*neighbors.max(1))
    return prob


def filter_low(rank, cut):
    if not len(rank) or not cut:
        return np.arange(len(rank))
    # Conservative floor for unusual views with many uncertain hypotheses.
    keep = rank >= cut
    keep[np.argsort(-rank, kind='stable')[:max(1, int(np.ceil(len(rank)*.35)))]] = True
    return np.flatnonzero(keep)


def views(base, corrected, quality, links, age, recovering):
    keep = np.arange(len(base))
    raw = base, links, keep
    clipped = crop_history(base, links, age), links, keep
    if age:
        return dict(base=raw, full=clipped, crop=clipped, geometry=raw, gate=raw)
    gain, cut = policy['recovery' if recovering else 'auto']
    shifted = blend(base, corrected, gain)
    indices = filter_low(ranking(quality, links), cut)
    adj = links[np.ix_(indices, indices)]
    return dict(base=raw, full=(shifted[indices], adj, indices), crop=raw,
                geometry=(shifted, links, keep), gate=(base[indices], adj, indices))


def frames(entry, fresh=False):
    idx = entry['index']
    folder = OUT/'reserve' if fresh else PARENT/'features'
    for block in (False, True):
        path = folder/(str(idx)+('-block' if block else '')+'.npz')
        if not path.exists():
            assert block
            continue
        with np.load(path) as r:
            x, q, p, offset, ptr, ids = (r[k] for k in ('x', 'q', 'pairs', 'offsets', 'ptr', 'ids'))
        p = p[:, :3].astype('i8')
        base, candidate, quality = predictions(x, q, p)
        for j, i in enumerate(ids):
            a, b = offset[j:j+2]
            u, v = ptr[j:j+2]
            links = np.zeros((b-a, b-a), bool)
            left, right, directed = p[u:v].T
            links[left-a, right-a] = directed
            yield i, j if block else None, base[a:b], candidate[a:b], quality[a:b], links


def reference(i, fresh=False):
    count, geometry, links, frame = expert if fresh else archive
    n = int(count[i])
    lines = geometry[i, :n].astype('f4')
    known, edges = links[i, :, :n, :n].astype(bool)
    return (lines[:, 0], known, edges & known), lines[:, 1:3], int(frame[i])


def fast_score(d, half, adj, known, positive, take):
    a, b = linear_sum_assignment(d[take])
    ha, hb = linear_sum_assignment(half[take])
    good = d[take[a], b] <= 1.
    i, j = take[a[good]], b[good]
    edge = adj[np.ix_(i, i)]
    hit = (edge & positive[np.ix_(j, j)]).sum()
    fp = (edge & known[np.ix_(j, j)]).sum()-hit
    return np.array([1, len(take), d.shape[1], len(i), int((half[take[ha], hb] <= .5).sum()),
                     hit, int(positive.sum()), fp], 'i8')


def dev_task(entry):
    assert entry['split'] == 2
    totals = np.zeros((3, len(GAINS), len(CUTS), 8), 'i8')
    for i, phase, base, shifted, prob, adj in frames(entry):
        if phase is not None and phase < 20:
            continue
        group = 0 if phase is None else 1 if phase < 26 else 2
        rank = ranking(prob, adj)
        choices = [filter_low(rank, t) for t in CUTS]
        (y, known, positives), _, _ = reference(i)
        for m, gain in enumerate(GAINS):
            line = blend(base, shifted, gain)
            d = np.linalg.norm(line[:, None]-y[None], axis=-1).mean(-1)
            h = np.linalg.norm(line.astype('f8')[:, None]-y[None], axis=-1).mean(-1)
            cache = {}
            for n, take in enumerate(choices):
                k = take.tobytes()
                if k not in cache:
                    cache[k] = fast_score(d, h, adj, known, positives, take)
                totals[group, m, n] += cache[k]
    return totals


def metrics(vec):
    n, pred, targets, hit, half, edge, total, fp = map(int, vec)
    return dict(frames=n, pred=pred, target_lanes=targets, tp=hit, half=half, true_edges=edge,
                target_edges=total, fp_known=fp, f1=2*hit/max(1, pred+targets),
                successor_recall=edge/max(1, total), edge_precision=edge/max(1, edge+fp))


def choose(tables, recovery=False):
    options = []
    for m, gain in enumerate(GAINS):
        for n, cut in enumerate(CUTS):
            items = [metrics(tab[m, n]) for tab in tables]
            ok = True
            for values, table in zip(items, tables):
                prior = metrics(table[0, 0])
                ok &= all(values[k] >= prior[k] for k in ('tp','half','true_edges','f1'))
                ok &= values['edge_precision'] >= prior['edge_precision']-.004
            pooled = metrics(sum(tab[m, n] for tab in tables))
            # Recovery prioritizes crossing the match threshold; avoid large-scale pruning there.
            score = ((.15 if recovery else 1.)*pooled['f1']+pooled['successor_recall']
                     +(pooled['tp']+pooled['half'])/max(1, pooled['target_lanes']))
            if recovery and cut > .025:
                ok = False
            options.append(dict(gain=gain, cut=cut, eligible=ok, score=score, groups=items))
    best = max((r for r in options if r['eligible']), key=lambda r:r['score'])
    return [best['gain'], best['cut']], options


def records(split):
    return [dict(r, index=i) for i, r in enumerate(read(PARENT/'split.json')['routes']) if r['split'] == split]


def select():
    meta = load(False)
    with mp.get_context('fork').Pool(16) as pool:
        totals = sum(pool.imap(dev_task, records(2)))
    auto, a = choose(totals[:1])
    recovery, r = choose(totals[1:], True)
    check = read(V3/'selection.json')['groups']
    for j, name in enumerate(('auto', 'first6', 'last10')):
        assert all(check[name]['full'][k] == v for k, v in metrics(totals[j, 0, 0]).items())
    choice = dict(auto=auto, recovery=recovery, checkpoint=meta['sha256'], epoch=meta['selected'],
                  normal_grid=a, recovery_grid=r, gate=read(OUT/'audit.json')['gate'])
    for grid in (a, r):
        print('selected', max((c for c in grid if c['eligible']), key=lambda c:c['score']))
    atomic_json(OUT/'selection.json', choice)



def summarize(counts):
    groups = {}
    for (g, key), val in counts.items():
        groups.setdefault(g, {})[key] = report(val)
    for tag in ('blackout', 'one_second'):
        assert groups[tag]['full'] == groups[tag]['crop']
    return groups


def confidence_hist(y, lines, score):
    # Raw candidate probability assessed before confidence-based filtering.
    d = np.linalg.norm(lines[:, None]-y[None], axis=-1).mean(-1)
    a, b = linear_sum_assignment(d)
    actual = np.zeros(len(lines))
    actual[a] = d[a, b] <= 1.
    key = np.minimum(9, (score*10).astype(int))
    return np.stack([np.bincount(key, weights=w, minlength=10) for w in
                     (np.ones(len(lines)), score, actual, (score-actual)**2)])


def calibration(hist):
    n, score, hits, se = hist
    return dict(samples=int(n.sum()), ece=float(abs(score-hits).sum()/max(1, n.sum())),
                brier=float(se.sum()/max(1, n.sum())), bins=hist.tolist())


def run_record(task):
    entry, fresh = task
    idx = entry['index']
    tag = ('expert-' if fresh else 'path-')+str(idx)
    rows = []
    total = defaultdict(Counter)
    stats = np.zeros((2, 4, 10))
    for i, phase, base, shifted, prob, links in frames(entry, fresh):
        if phase is None and not rows:
            state = Scores()
        if phase == 0:
            add(total, state.total)
            state = Scores()
        age = (phase+1)/10. if phase is not None and phase < 20 else 0.
        predictions_now = views(base, shifted, prob, links, age, phase is not None and phase >= 20)
        target, sides, frame = reference(i, fresh)
        pose = (other_poses if fresh else poses)[i]
        row = state.update(predictions_now, pose, phase, target)
        if phase is None:
            stats[0] += confidence_hist(target[0], base, prob[:, 1])
            stats[1] += confidence_hist(target[0], shifted, prob[:, 3])
            image = f'{tag}-{len(rows)}.jpg'
            src = ((ROOT/entry['route']/'front'/f'{frame:08d}.jpg') if fresh else
                   V3/'viewer'/f'held-{idx}-{len(rows)}.jpg')
            shutil.copyfile(src, WEB/image)
            row.update(frame=frame, image=image, blocked={}, ref=cm(target[0]), sides=cm(sides), roads=[])
            rows.append(row)
        else:
            assert rows[30+phase]['frame'] == frame
            rows[30+phase]['blocked']['30'] = row
    add(total, state.total)
    dump_clip(tag, rows)
    return total, dict(name=tag, route=entry['route'], length=len(rows)), stats


def cohort(fresh):
    load()
    if fresh:
        assert read(OUT/'reserve.json')['audit'] == digest(OUT/'audit.json')
    jobs = read(OUT/'audit.json')['reserve'] if fresh else records(3)
    out = 'fresh' if fresh else 'held'
    agg, clips, by_route = defaultdict(Counter), [], []
    hist = np.zeros((2, 4, 10))
    with mp.get_context('fork').Pool(10) as pool:
        for cnt, meta, stats in pool.imap(run_record, [(r, fresh) for r in jobs]):
            add(agg, cnt)
            hist += stats
            clips.append(meta)
            by_route.append([cnt['auto', key] for key in ('base', 'full')])
    groups = summarize(agg)
    if not fresh:
        compare_parent(groups, read(V3/'held.json')['groups'])
    check = read(OUT/'audit.json')['summary']['frames'] if fresh else 9857
    assert groups['auto']['base']['frames'] == check
    atomic_json(OUT/(out+'.json'), dict(groups=groups, clips=clips, by_route=by_route,
                                       calibration=[calibration(h) for h in hist],
                                       selection=digest(OUT/'selection.json')))
    print(out, groups['auto']['full'])
    if not fresh:
        shutil.copyfile(PARENT/'split.json', OUT/'split.json')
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
    estimate = views(*predictions(x, q, p), adj, age, bool(recovery))
    target = targets(i)
    known, edge = (target[k].numpy().astype(bool) for k in ('known', 'edges'))
    ref = target['center'].numpy()
    row = state.update(estimate, pose, t, (ref, known, known & edge),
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
    assert read(OUT/'selection.json')['checkpoint'] == checkpoint['sha256']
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
    compare_parent(groups, read(V3/'original.json')['groups'])
    clips = [dict(name=f'old-{c}', length=100, route=f'原片 {c+1:02d}') for c in range(50)]
    atomic_json(OUT/'original.json', dict(groups=groups, clips=clips, selection=digest(OUT/'selection.json')))
    print('5k', groups['auto']['full'])


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'web':
        from review_metis_v4 import web
        web()
    elif stage == 'replay':
        replay()
    else:
        assert stage in ('held', 'fresh')
        cohort(stage == 'fresh')
