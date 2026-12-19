"""Same-frame V4/V5 comparisons. Decisions are made on split 2 only."""
from collections import defaultdict, Counter
import multiprocessing as mp
import sys
import shutil
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import report_metis_v4 as v4
from diagnose_metis_v5 import BASE, foundation
from prepare_metis_v4 import OUT, WEB, read, digest, atomic_json, PARENT
from evaluate_metis_v2 import dump_clip
from report_metis_v3 import Scores, compare_parent, add
from decode_metis_v2 import associations
from score_metis_v2 import report, cm
from metis_map_v4 import axes
from metis_v2 import relative
from metis_map_v5 import JunctionNet, encode, frame, relations, apply_delta, attach
from memory_metis_v5 import Tracks, History, associate

smooth = None
GAINS = (0., .35, .65, 1., 1.35, 1.7)
CUTS = (1., .98, .9, .75, .6, .4)
STRENGTH = (0., .15, .3, .5, .8, 1.2, 1.8)
ARMS = ('base','geometry','topology','strict','full')


def load(lock=True):
    global net, plan, expert_train_poses
    expert_train_poses = np.load(v4.V3/'expert-poses.npy',mmap_mode='r')
    foundation()
    t = read(OUT/'trained.json')
    assert digest(OUT/'gate.json') == t['audit']
    assert digest(BASE/'selection.json') == read(OUT/'gate.json')['v4']
    assert digest(OUT/'best.pt') == t['sha256']
    net = JunctionNet()
    net.load_state_dict(torch.load(OUT/'best.pt', map_location='cpu', weights_only=True))
    net.eval().requires_grad_(False)
    if lock:
        plan = read(OUT/'selection.json')
        assert plan['checkpoint'] == t['sha256']
    return t


def read_matcher(info):
    from match_metis_v5 import Matcher
    path = OUT/('match-%02d.pt'%info['selected'])
    assert info['policy'] == digest(OUT/'selection.json') and info['sha'] == digest(path)
    model = Matcher()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.eval().requires_grad_(False)


def stream(entry, expert=False, block=False, training=False):
    folder = (BASE/'reserve' if expert else PARENT/'features')
    if training:
        assert expert and entry['split'] == 1
        folder = v4.V3/'experts'
    path = folder/(str(entry['index'])+('-block' if block else '')+'.npz')
    with np.load(path) as f:
        x, q, p, offset, ptr, ids = (f[k] for k in ('x','q','pairs','offsets','ptr','ids'))
    p = p[:, :3].astype('i8')
    enc = encode(x.astype('f4'), q, p)
    for j, i in enumerate(ids):
        phase = j if block else None
        pose = (expert_train_poses if training else (v4.other_poses if expert else v4.poses))[i]
        lines, adj, _, z, score = frame(enc, p, *offset[j:j+2], *ptr[j:j+2], phase)
        yield i, phase, (lines, adj, z, score, pose)


@torch.inference_mode()
def refine(obs):
    q, adj, z, score, pose = obs
    pairs, values = relations(q, adj, score)
    shift, confidence, edge = net(torch.from_numpy(z), torch.from_numpy(pairs), torch.from_numpy(values))
    delta = shift.numpy() @ axes(q).transpose(0, 2, 1)
    strength = np.zeros(adj.shape, 'f4')
    strength[tuple(pairs.T)] = edge.sigmoid().numpy()
    trust = confidence.sigmoid().numpy()
    return delta, strength, trust


def select_geometry(entry):
    assert entry['split'] == 2
    result = np.zeros((len(GAINS), len(CUTS), 8), 'i8')
    for i, _, obs in stream(entry):
        q, adj, *_ = obs
        delta, prob, _ = refine(obs)
        y, known, target = v4.reference(i)[0]
        for g, gain in enumerate(GAINS):
            s = apply_delta(q, delta, gain)
            distance = np.linalg.norm(s[:, None]-y[None], axis=-1).mean(-1)
            a, b = linear_sum_assignment(distance)
            use = distance[a,b] <= 1.
            a, b = a[use], b[use]
            d = np.linalg.norm(s.astype('f8')[:, None]-y[None], axis=-1).mean(-1)
            c, e = linear_sum_assignment(d)
            n = int((d[c,e] <= .5).sum())
            true = target[np.ix_(b,b)]
            valid = known[np.ix_(b,b)]
            raw = adj[np.ix_(a,a)]
            allow = attach(s, adj, prob, .4)[np.ix_(a,a)]
            added = allow[None] & (prob[np.ix_(a,a)][None] >= np.asarray(CUTS)[:,None,None])
            pred = raw[None] | added
            row = result[g]
            row[:, :5] += [1,len(s),len(y),len(a),n]
            row[:, 5] += (pred & true).sum((1,2))
            row[:, 6] += target.sum()
            row[:, 7] += (pred & valid & ~true).sum((1,2))
    return result


def matched(q, y):
    d = np.linalg.norm(q[:, None]-y[None], axis=-1).mean(-1)
    a,b = linear_sum_assignment(d)
    good = d[a,b] <= 1.
    indices = np.full(len(y), -1)
    indices[b[good]] = a[good]
    return indices


def select_association(job):
    entry, gain = job
    assert entry['split'] == 2
    previous = None
    output = np.zeros((len(STRENGTH), 2), 'i8')
    for i, _, obs in stream(entry):
        q, adj, _, _, pose = obs
        delta, prob, quality = refine(obs)
        trust = quality[:, 0]
        q = apply_delta(q, delta, gain)
        y = v4.reference(i)[0][0]
        indices = matched(q, y)
        if previous is not None:
            old, stamp, before, ids, p = previous
            motion = relative(stamp, pose)
            u, v = associations(before, y, motion, .5)
            a,b = ids[u], indices[v]
            sel = (a >= 0) & (b >= 0)
            if sel.any():
                for j, scale in enumerate(STRENGTH):
                    left, right = associate(old, q, motion, p, trust, scale)
                    link = np.full(len(old), -1)
                    link[left] = right
                    output[j] += [sel.sum(), (link[a[sel]] == b[sel]).sum()]
        previous = q, pose, y, indices, trust
    return output


def select():
    t = load(False)
    entries = v4.records(2)
    with mp.get_context('fork').Pool(15) as pool:
        totals = sum(pool.imap(select_geometry, entries))
        base = v4.metrics(totals[0,0])
        assert base['frames'] == 9598
        grid = []
        for g, gain in enumerate(GAINS):
            for j, cut in enumerate(CUTS):
                s = v4.metrics(totals[g,j])
                ok = all(s[k] >= base[k] for k in ('f1','tp','half','true_edges'))
                ok &= s['edge_precision'] >= max(.96, base['edge_precision']-.008)
                # Prefer a conservative threshold when gains have saturated.
                rank = (s['successor_recall']+s['f1']+.6*s['half']/s['target_lanes']+
                        .45*s['edge_precision'])
                grid.append(dict(gain=gain, cut=cut, eligible=ok, rank=rank, **s))
        pick = max((r for r in grid if r['eligible']), key=lambda r:r['rank'])
        print('dev V4',base,'selected',pick)
        counts = sum(pool.imap(select_association, [(e,pick['gain']) for e in entries]))
    pairs = [dict(scale=s, both=int(b), stable=int(t), switches=int(b-t)) for s,(b,t) in zip(STRENGTH,counts)]
    best = max(pairs, key=lambda x:x['stable'])
    print('association', pairs)
    plan = dict(checkpoint=t['sha256'], epoch=t['selected'], grid=grid,
                gain=pick['gain'], cut=pick['cut'], scale=best['scale'], association=pairs,
                gate=read(OUT/'gate.json')['gate'])
    atomic_json(OUT/'selection.json', plan)


class Evaluation:
    def __init__(self, history=None):
        self.state = Scores()
        self.history = history or History()
        self.extended = 0
        self.active = 0
        self.mapping = {}, {}
        self.past = None
        if history is None and smooth is not None:
            from smooth_metis_v5 import Filter
            if smooth.get('recent'):
                from recent_metis_v5 import Recent
                self.temporal = Recent(smooth['recent'])
            else:
                self.temporal = Filter(smooth['mode'])
        if history is None and smooth is None:
            for k in ('strict', 'full'):
                from match_metis_v5 import LearnedTracks
                self.state.ids[k] = LearnedTracks(matcher, temp) if temp else Tracks(plan['scale'])

    def observe(self, obs):
        q, adj, z, score, pose = obs
        delta, probability, trust = refine(obs)
        moved = apply_delta(q, delta, plan['gain'])
        graph = attach(moved, adj, probability, plan['cut'])
        if any(mode):
            from correct_metis_v5 import components, adjust
            terms = components(moved, graph, trust[:,0], pose, self.past)
            self.past = moved, pose, trust[:,0]
            moved = adjust(moved, terms, mode)
        self.history.observe(q, pose)
        if smooth is not None:
            if smooth.get('recent'):
                live = self.temporal(moved,graph,pose,trust[:,0])
                return dict(base=(q,adj), geometry=(moved,adj), topology=(moved,graph),
                            strict=live, full=live), []
            filtered = self.temporal.update(moved,pose,trust[:,0])
            return dict(base=(q,adj), geometry=(moved,adj), topology=(moved,graph),
                        strict=(filtered,graph), full=(filtered,graph)), []
        for k in ('strict', 'full'):
            if temp:
                from match_metis_v5 import describe
                self.state.ids[k].current = describe(obs,moved,trust)
            else:
                self.state.ids[k].trust = trust[:,0]
        return dict(base=(q,adj), geometry=(moved,adj), topology=(moved,graph),
                    strict=(moved,graph), full=(moved,graph)), []

    def hidden(self, obs, phase):
        q, adj, _, _, pose = obs
        output = {k:(q,adj) for k in ARMS}
        extra = []
        if phase < 15:
            strict, _ = self.history.project(q, pose, False)
            proj, extra = self.history.project(q, pose, True)
            output['strict'] = (strict, adj)
            output['full'] = (proj, adj)
            self.extended += len(extra)
            self.active += int(bool(extra))
        return output, extra

    def step(self, obs, phase, get_target, legacy=None):
        q, adj, _, _, pose = obs
        predicted, extra = self.observe(obs) if phase is None else self.hidden(obs, phase)
        # Never inject references into inference. Legacy overlays are display-only.
        target, sides, frame_id = get_target()
        tag = v4.phases(phase)[0]
        def switches(k):
            s = self.state.total[tag,k]
            return s["both"]-s["stable"]
        old = {k:switches(k) for k in ARMS}
        rows = self.state.update({k:(line, link, np.arange(len(line))) for k,(line,link) in predicted.items()},
                                 pose, phase, target)
        for k in ARMS:
            rows[k]['switch'] = int(switches(k)-old[k])
            if phase is None and smooth and smooth.get('recent') and k in ('strict','full'):
                rows[k]['carried'] = len(rows[k]['p'])-len(q)
                novel = predicted[k][1].copy()
                novel[:len(q),:len(q)] &= ~predicted['topology'][1]
                rows[k]['memoryEdges'] = np.column_stack(np.where(novel)).tolist()
        if legacy is not None:
            for k in ARMS:
                for field in ('queries','sides'):
                    rows[k][field] = legacy['full'][field]
                    if rows[k].get('carried') and rows[k][field] is not None:
                        rows[k][field] = rows[k][field]+[None]*rows[k]['carried']
            rows['roads'] = legacy.get('roads', [])
        if extra:
            rows['full']['extension'] = [[idx, end, *cm(np.array([a,b]))] for idx,end,a,b in extra]
        if phase is None:
            rows.update(frame=frame_id, blocked={}, ref=cm(target[0]), sides=cm(sides))
        if phase is not None and phase >= 20:
            from review_metis_v4 import verify_reentry
            verify_reentry(rows['base'], rows['full'], self.mapping)
        return rows


def record(job):
    entry, expert = job
    idx = entry['index']
    tag = ('expert-' if expert else 'path-')+str(idx)
    main = Evaluation()
    rows = []
    for i, phase, obs in stream(entry, expert):
        rows.append(main.step(obs, phase, lambda:v4.reference(i, expert)))
        rows[-1]['image'] = f'{tag}-{len(rows)-1}.jpg'
        if len(rows)==30:
            import copy
            hidden = Evaluation(copy.deepcopy(main.history))
    for i, phase, obs in stream(entry, expert, True):
        view = hidden.step(obs, phase, lambda:v4.reference(i, expert))
        assert rows[phase+30]['frame'] == v4.reference(i, expert)[2]
        rows[phase+30]['blocked']['30'] = view
    add(main.state.total, hidden.state.total)
    dump_clip(tag, rows)
    return main.state.total, dict(name=tag, length=len(rows), route=entry['route'],
                                  segments=hidden.extended, active=hidden.active)


def legacy_reference(i, row):
    target = truth5k(i)
    known, edges = (target[k].numpy().astype(bool) for k in ('known','edges'))
    y = target['center'].numpy()
    sides = np.stack([target[k].numpy() for k in ('left','right')], 1)
    return (y, known, known & edges), sides, row['frame']


def replay_clip(c):
    import copy
    tag = f'old-{c}'
    legacy = read(BASE/'viewer'/(tag+'.json'))
    main = Evaluation()
    trials, rows = {}, []
    with np.load(OUT/'old'/f'{c}.npz') as archive:
        def cached(start):
            return tuple(archive[f'{start}-{j}-{k}'] for k in range(5))
        for j, item in enumerate(legacy):
            i = c*100+j
            def get_target():
                return legacy_reference(i, item)
            if j in (30,60):
                trials[j] = Evaluation(copy.deepcopy(main.history))
            row = main.step(cached(0), None, get_target, item)
            assert row['base']['counts'] == item['full']['counts']
            row['image'] = item['image']
            for start, tracker in trials.items():
                t = j-start
                if t < 36:
                    ref = item['blocked'][str(start)]
                    view = tracker.step(cached(start), t, get_target, ref)
                    assert view['base']['counts'] == ref['full']['counts']
                    row['blocked'][str(start)] = view
            rows.append(row)
    for trial in trials.values():
        add(main.state.total, trial.state.total)
    dump_clip(tag, rows)
    return main.state.total, dict(name=tag, length=100, route=f'原片 {c+1:02d}',
                                  segments=sum(s.extended for s in trials.values()),
                                  active=sum(s.active for s in trials.values()))


def cohort(which, steady=False, recent=False):
    global truth5k, matcher, temp, mode, smooth
    load()
    destination = OUT
    if steady:
        import evaluate_metis_v2 as storage
        from smooth_metis_v5 import chosen
        smooth = chosen()
        assert smooth['source'] == digest(OUT/'correction.json') and smooth['eligible']
        if recent:
            smooth['recent'] = read(OUT/'recent.json')['best']['config']
            assert read(OUT/'recent.json')['source'] == digest(OUT/'sliding.json')
            smooth['policies'].append(digest(OUT/'recent.json'))
        destination = OUT/('linked' if recent else 'steady')
        storage.WEB = destination/'viewer'
        storage.WEB.mkdir(parents=True, exist_ok=True)
    identity = read(OUT/'identity.json')
    assert identity['match'] == digest(OUT/'match.json')
    matcher = read_matcher(read(OUT/'match.json'))
    temp = identity['temp']
    extra = read(OUT/'correction.json')
    assert extra['selection'] == digest(OUT/'selection.json')
    mode = extra['mode']
    legacy = which=='replay'
    expert = which=='fresh'
    out = 'original' if legacy else which
    if legacy:
        status = read(OUT/'legacy.json')
        assert status['v4'] == digest(BASE/'selection.json') and status['clips']==50
        truth5k = v4.Targets()
        jobs = range(50)
    else:
        entries = read(BASE/'audit.json')['reserve'] if expert else v4.records(3)
        jobs = [(r,expert) for r in entries]
    agg, clips, by_route = defaultdict(Counter), [], []
    with mp.get_context('fork').Pool(10) as pool:
        for stats, clip in pool.imap(replay_clip if legacy else record, jobs):
            add(agg, stats)
            clips.append(clip)
            by_route.append([stats['auto', key] for key in ('base','full')])
    groups = {}
    for (key, arm), counts in agg.items():
        groups.setdefault(key, {})[arm] = report(counts)
    compare_parent(groups, read(BASE/(out+'.json'))['groups'])
    assert groups['recovery']['base'] == groups['recovery']['full']
    if not recent:
        assert groups['auto']['base']['pred'] == groups['auto']['full']['pred']
    else:
        assert groups['auto']['base']['pred'] <= groups['auto']['full']['pred']
    atomic_json(destination/(out+'.json'), dict(smoothing=smooth and smooth['policies'], groups=groups, clips=clips, by_route=by_route,
                                        selection=digest(OUT/'selection.json'), identity=digest(OUT/'identity.json'),
                                        correction=digest(OUT/'correction.json')))
    print(out, 'auto', groups['auto']['full'])
    print('one second', groups['one_second']['full'])
    if out == 'held':
        shutil.copyfile(PARENT/'split.json', destination/'split.json')
        import diagnose_metis_v2 as bootstrap
        bootstrap.OUT = destination
        bootstrap.uncertainty()


if __name__ == '__main__':
    recent = sys.argv[1].startswith('linked-')
    steady = sys.argv[1].startswith('steady-') or recent
    stage = sys.argv[1].removeprefix('steady-').removeprefix('linked-')
    if stage == 'select':
        select()
    elif stage == 'web':
        from review_metis_v5 import web
        web(steady, recent)
    else:
        assert stage in ('held','fresh','replay')
        cohort(stage, steady, recent)
