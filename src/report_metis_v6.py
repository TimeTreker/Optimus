"""Same-frame ablations. Hyperparameters are chosen on split 2, never by the failure list."""
import sys
from collections import defaultdict, Counter
import multiprocessing as mp
import numpy as np
import torch
import diagnose_metis_v6 as data
from diagnose_metis_v6 import BASE, FIVE, frozen, five, outages
from prepare_metis_v4 import OUT, WEB, digest, read, atomic_json
from metis_map_v6 import MapHead, snapshot
from decode_metis_v6 import infer, decode, revisit, LocalIDs
from score_metis_v2 import measure, report, graph, cm, phases
from evaluate_metis_v2 import dump_clip
from report_metis_v3 import Scores, add
from decode_metis_v2 import Identity


# gain, same-direction merge distance, link acceptance, past confidence, hidden confidence
LIVE = [(g,m,c,p,0.) for g in (0.,.75,1.25) for m,c,p in (
    (.0,.0,1.),(.5,.35,1.),(.8,.65,1.),(1.,.80,1.),(.8,.65,.55),(.8,.65,.25),(.8,.65,.08),(1.,.8,.1),(1.15,.9,.2))]
BALANCED = [LIVE[0],(.75,.8,.65,.55,0.)]+[
    (.75,m,c,p,t) for m,c,p in ((.65,.35,.12),(.8,.4,.15),(.8,.55,.25),(.95,.65,.12),(.85,.55,.08))
    for t in (.04,.11,.2)]
MASK = [(g,.8,.65,p,t) for g in (0.,.75,1.25) for p in (1.,.45,.15) for t in (0.,.15,.35)]
ARMS = ('base','raw','clean','full')


def load():
    global model
    data.load()
    trained = read(OUT/'trained.json')
    assert trained['sha256']==digest(OUT/'best.pt')
    assert trained['audit']==digest(OUT/'gate.json')
    assert read(OUT/'gate.json')['policy']==digest(FIVE/'recent.json')
    model = MapHead()
    model.load_state_dict(torch.load(OUT/'best.pt',weights_only=True,map_location='cpu'))
    model.eval().requires_grad_(False)
    return trained['sha256']


def bank_update(bank, v5, obs):
    if bank and not .001 < obs[-1][0]-bank[-1].pose[0] <= .35:
        bank.clear()
    bank.append(snapshot(v5,obs,bank[-1] if bank else None))
    del bank[:-31]


def options(bank,pose,grid):
    prediction = infer(model,bank[-1],pose)
    past = revisit(bank,pose)
    return [decode(bank[-1],pose,prediction,past,config) for config in grid]


def choose(entry):
    assert entry['split']==2
    bank, v5 = [], five.Evaluation()
    total = defaultdict(Counter)
    prev, tracks = {}, {}
    for j,(i,_,obs) in enumerate(five.stream(entry)):
        bank_update(bank,v5,obs)
        pose = obs[-1]
        cases = options(bank,pose,grid_live)
        target = frozen.reference(i)[0]
        for k,out in enumerate(cases):
            key = ('auto',k)
            ident = tracks.setdefault(key,LocalIDs(.45 if k else 0.))
            ids = ident.publish(out.q,pose)
            counts,prev[key] = measure(out.q,out.links,ids,*target,prev.get(key),pose)
            total[key].update(counts)
        if j%10==9 and i+10 < entry['end']:
            stamp = frozen.poses[i+10]
            if abs(stamp[0]-pose[0]-1.)>=.01:
                continue
            if balanced:
                continue
            cases = options(bank,stamp,MASK)
            goal = frozen.reference(i+10)[0]
            for k,out in enumerate(cases):
                cnt = measure(out.q,out.links,np.arange(len(out.q)),*goal)[0]
                total['mask',k].update(cnt)
                total['mask',k]['any_hit'] += int(cnt['true_edges']>0)
    return total


def select(focus=False):
    global grid_live,balanced
    balanced = focus
    grid_live = BALANCED if balanced else LIVE
    checksum = load()
    total = defaultdict(Counter)
    with mp.get_context('fork').Pool(18) as pool:
        for stats in pool.imap(choose,frozen.records(2)):
            add(total,stats)
    info = dict(checkpoint=checksum)
    for name,grid in [('auto',grid_live),('mask',MASK)]:
        if balanced and name=='mask':
            parent = read(OUT/'selection.json')
            assert parent['checkpoint']==checksum
            info['mask'] = parent['mask']
            info['first'] = digest(OUT/'selection.json')
            continue
        options = [dict(config=g,**report(total[name,k])) for k,g in enumerate(grid)]
        before = options[0]
        if name=='auto':
            baseline = read(FIVE/'recent.json')['best']
            for field in ('frames','tp','half','true_edges','fp_known','repeated','switches'):
                assert before[field]==baseline[field],(field,before[field],baseline[field])
            def key(x):
                return (x['tp']+1.25*x['half']+4*x['true_edges']-5*x['fp_known']-
                        2*x['switches']-.2*x['repeated']+6000*x['f1'])
            eligible = [x for x in options if all(x[f]>=before[f] for f in
                        ('f1','tp','half','stable_rate','true_edges','edge_precision'))]
        else:
            def key(x):
                return x['tp']+x['half']+4*x['true_edges']+6*x['any_hit']-5*x['fp_known']+1500*x['f1']
            eligible = [x for x in options if x['edge_precision']>=.95] or options
        if balanced:
            safe = [x for x in eligible if x['precision']>=before['precision']+.004 and x['switches']<=before['switches']]
            eligible = safe or eligible
        chosen = max(eligible,key=key)
        info[name] = dict(chosen=chosen,grid=options)
        print(name,before,chosen)
    atomic_json(OUT/('balanced.json' if balanced else 'selection.json'),info)


def arms(bank,pose,baseline,masked):
    config = mask if masked else live
    raw = [config[0],0.,0.,1.,0.]
    clean = [*config[:3],1.,config[-1]]
    outputs = options(bank,pose,[raw,clean,config])
    return dict(zip(ARMS,[None]+outputs)), {k:(out.q,out.links) if out else baseline
                                          for k,out in zip(ARMS,[None]+outputs)}


def mark_wrong(q,adj,target):
    # Evaluation overlay, after prediction. Only endpoints with a known directed relation.
    y,known,positive = target
    idx = five.matched(q.astype('f4'),y)
    keep = np.flatnonzero(idx>=0)
    a,b = np.where(known[np.ix_(keep,keep)] & ~positive[np.ix_(keep,keep)] &
                   adj[np.ix_(idx[keep],idx[keep])])
    return np.column_stack([idx[keep[a]],idx[keep[b]]]).tolist()


class Run:
    def __init__(self, parent=None):
        self.state = Scores()
        self.five = five.Evaluation(parent.five.history if parent else None)
        self.bank = parent.bank.copy() if parent else []
        self.extended = self.active = 0
        if not parent and live!=list(LIVE[0]):
            self.state.ids['full'] = LocalIDs(.45)
            self.state.ids['clean'] = LocalIDs(.45)

    def step(self,obs,phase,reference,original=None):
        pose = obs[-1]
        if phase is None:
            bank_update(self.bank,self.five,obs)
            s = self.bank[-1]
            baseline = s.q,s.links
        else:
            v5views,extra = self.five.hidden(obs,phase)
            baseline = v5views['full']
        if phase is not None and phase>=20:
            predictions = {k:baseline for k in ARMS}
            meta = dict.fromkeys(ARMS)
        else:
            meta,predictions = arms(self.bank,pose,baseline,phase is not None)
        target,sides,frame_id = reference()
        tag = phases(phase)[0]
        def switches(k):
            c = self.state.total[tag,k]
            return c['both']-c['stable']
        prev = {k:switches(k) for k in ARMS}
        rows = self.state.update({k:(q,g,np.arange(len(q))) for k,(q,g) in predictions.items()},
                                 pose,phase,target)
        if original is not None:
            assert original['full']['counts'] == rows['base']['counts']
            rows['roads'] = original.get('roads',[])
        for key in ARMS:
            row = rows[key]
            row['switch'] = int(switches(key)-prev[key])
            row['wrong'] = mark_wrong(*predictions[key],target)
            result = meta[key]
            if result is not None:
                row.update(result.meta())
                indices = result.sources
                if phase is not None:
                    ext = len(row['extension'])
                    self.extended += ext*int(key=='full')
                    self.active += int(key=='full' and ext>0)
            else:
                indices = range(len(row['p']))
            if original is not None:
                for attr in ('queries','sides'):
                    array = original['full'].get(attr)
                    if array is not None:
                        row[attr] = [array[k] if 0<=k<len(array) else None for k in indices]
        if phase is None:
            rows.update(frame=frame_id,ref=cm(target[0]),sides=cm(sides),blocked={})
        elif phase < 20:
            rows['base']['extension'] = [[idx,end,*cm(np.array([a,b]))] for idx,end,a,b in extra]
            rows['elapsed'] = float(pose[0]-self.bank[-1].pose[0])
        else:
            assert all(rows[k]['p']==rows['base']['p'] and rows[k]['links']==rows['base']['links']
                       for k in ARMS)
        return rows


def timed(entry,expert,at,rows):
    results = []
    for j,dest,age,baseline,extra in outages(entry,expert):
        pose = (frozen.other_poses if expert else frozen.poses)[dest]
        bank = at[j]
        assert abs(pose[0]-bank[-1].pose[0]-age)<.001
        meta,pred = arms(bank,pose,baseline,True)
        target,_,stamp = frozen.reference(dest,expert)
        counts = {}
        view = dict(elapsed=age)
        for k,(q,g) in pred.items():
            ids = np.arange(len(q))
            c = measure(q,g,ids,*target)[0]
            counts[k] = dict(c)
            view[k] = dict(graph(q,g,ids,c),switch=0,wrong=mark_wrong(q,g,target))
            if meta[k]:
                view[k].update(meta[k].meta())
            else:
                view[k]['extension'] = [[idx,end,*cm(np.array([a,b]))] for idx,end,a,b in extra]
        ix = j+10
        assert rows[ix]['frame']==stamp
        if evidence is not None:
            assert counts['base']==evidence[entry['index'],ix]['counts']['full']
        if ix==39:
            for k in ARMS:
                assert rows[ix]['blocked']['30'][k]['counts']==view[k]['counts']
        elif abs(age-1.)<.01:
            rows[ix]['sweep'] = view
            results.append(dict(index=entry['index'],offset=ix,elapsed=age,frame=stamp,counts=counts))
    return results


def record(job):
    entry,expert = job
    name = ('expert-' if expert else 'path-')+str(entry['index'])
    main = Run()
    rows,at = [],{}
    for j,(i,_,obs) in enumerate(five.stream(entry,expert)):
        row = main.step(obs,None,lambda:frozen.reference(i,expert))
        row['image'] = f'{name}-{j}.jpg'
        rows.append(row)
        if j==29:
            hidden = Run(main)
            # Hidden branch owns the pre-mask V5 two-observation archive.
            import copy
            hidden.five.history = copy.deepcopy(main.five.history)
        if j%10==9:
            at[j] = main.bank.copy()
    for i,t,obs in five.stream(entry,expert,True):
        rows[t+30]['blocked']['30'] = hidden.step(obs,t,lambda:frozen.reference(i,expert))
    add(main.state.total,hidden.state.total)
    sweep = timed(entry,expert,at,rows)
    dump_clip(name,rows)
    return main.state.total,dict(name=name,route=entry['route'],length=len(rows)),sweep


def replay(c):
    import copy
    name = f'old-{c}'
    legacy = read(FIVE/'linked'/'viewer'/(name+'.json'))
    main = Run()
    trials, rows = {},[]
    with np.load(FIVE/'old'/f'{c}.npz') as archive:
        def cached(start):
            return tuple(archive[f'{start}-{j}-{k}'] for k in range(5))
        for j,item in enumerate(legacy):
            def ref():
                return five.legacy_reference(c*100+j,item)
            if j in (30,60):
                trials[j] = Run(main)
                trials[j].five.history = copy.deepcopy(main.five.history)
            row = main.step(cached(0),None,ref,item)
            row['image'] = item['image']
            for start,tracker in trials.items():
                t = j-start
                if t<36:
                    row['blocked'][str(start)] = tracker.step(cached(start),t,ref,item['blocked'][str(start)])
            rows.append(row)
    for trial in trials.values():
        add(main.state.total,trial.state.total)
    dump_clip(name,rows)
    return main.state.total,dict(name=name,length=len(rows),route=f'原片 {c+1:02d}'),[]


def guard_selection():
    # Select a second operating point with a count constraint, before opening any review cohort.
    selected = read(OUT/'balanced.json')
    options = selected['auto']['grid']
    base = options[0]
    eligible = [x for x in options if x['precision']>=base['precision']+.004 and
                all(x[field]>=base[field] for field in
                    ('f1','tp','half','true_edges','edge_precision','stable_rate','stable')) and
                x['switches']<=base['switches']]
    chosen = max(eligible,key=lambda x:x['true_edges'])
    folder = OUT/'guard'
    (folder/'viewer').mkdir(exist_ok=True,parents=True)
    atomic_json(folder/'policy.json',dict(policy=digest(OUT/'balanced.json'),chosen=chosen))
    print('stable count constraint',chosen)


def evaluate(name,guard=False):
    global live,mask,evidence
    plan = read(OUT/'balanced.json')
    assert plan['first']==digest(OUT/'selection.json')
    assert load()==plan['checkpoint']
    live,mask = [plan[k]['chosen']['config'] for k in ('auto','mask')]
    destination,policy = OUT,OUT/'balanced.json'
    if guard:
        import evaluate_metis_v2 as storage
        destination = OUT/'guard'
        storage.WEB = destination/'viewer'
        policy = destination/'policy.json'
        assert read(policy)['policy']==digest(OUT/'balanced.json')
        live = read(policy)['chosen']['config']
    old,expert = name=='original',name=='fresh'
    evidence = None
    if old:
        jobs = list(range(50))
        five.truth5k = frozen.Targets()
    else:
        entries = read(BASE/'audit.json')['reserve'] if expert else frozen.records(3)
        jobs = [(e,expert) for e in entries]
        evidence = {(r['index'],r['offset']):r for r in read(FIVE/(name+'-sweep.json'))}
    agg,clips,by_route,sweep = defaultdict(Counter),[],[],[]
    with mp.get_context('fork').Pool(14) as pool:
        for stats,clip,windows in pool.imap(replay if old else record,jobs):
            add(agg,stats)
            clips.append(clip)
            by_route.append([stats['auto',k] for k in ('base','full')])
            sweep.extend(windows)
    parent = read(FIVE/'linked'/(name+'.json'))['groups']
    groups = {}
    for (key,arm),counts in agg.items():
        groups.setdefault(key,{})[arm] = report(counts)
        if arm=='base':
            for k,v in counts.items():
                assert parent[key]['full'][k]==v,(name,key,k,v,parent[key]['full'][k])
    if not old:
        assert len(sweep)==(1121 if expert else 875)
        groups['timed'] = {}
        for k in ARMS:
            data_rows = [r['counts'][k] for r in sweep]
            counts = Counter()
            for row in data_rows:
                counts.update(row)
            hit = sum(x['true_edges']>0 for x in data_rows)
            nonempty = sum(x['target_edges']>0 for x in data_rows)
            groups['timed'][k] = dict(report(counts),any_hit=hit,nonempty=nonempty,zero=nonempty-hit)
        atomic_json(destination/(name+'-sweep.json'),sweep)
    atomic_json(destination/(name+'.json'), dict(selection=digest(policy),groups=groups,
                                         clips=clips,by_route=by_route))
    print(name,groups['auto']['full'],groups.get('timed',{}).get('full'))


if __name__ == '__main__':
    key = sys.argv[1]
    if key in ('dev','balance'):
        select(key=='balance')
    elif key=='guard':
        guard_selection()
    else:
        name = key.removeprefix('guard-')
        evaluate('original' if name=='replay' else name, key!=name)
