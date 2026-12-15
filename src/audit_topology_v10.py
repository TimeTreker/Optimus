"""Paired V7 through V10, including the full handoff window. Targets are scoring only."""
import copy
import gzip
import json
import multiprocessing as mp
from collections import Counter,defaultdict
import sys
import time

import numpy as np
import torch

from audit_topology_v5 import cm,score,report,continuity,compact,CODES,BLANK
from audit_topology_v6 import check_points
from topology_v5_data import OUT,ROOT,Inputs,Targets,read,digest,MANIFEST,atomic_json,provenance
from diagnose_topology_v6 import observe,EMPTY
from diagnose_topology_v8 import V7,frozen
from diagnose_topology_v9 import assigned
from diagnose_topology_v10 import V9,PRIOR,verify
from train_topology_v10 import load_stream
from point_topology import render
from connected_recovery import predict_graph
from precision_recovery import Refiner,refine,residual_weight
from gated_recovery import AdjustmentGate,adjust
from recovery_topology import RecoveryTopology
from audit_topology_v8 import group_names,SCENARIOS

DEST = OUT
COMBINED = dict(steady=('cal','cautious',1.))
MORE = dict(ramp=(None,'ramp',1.),safe=(None,'safe',1.),cal=('cal','short',1.),
            grad=('cal','ramp',1.),aware=('cal','safe',1.),moderate=('cal','safe',.5))
BASELINES = ('shape','gate7','early')
VARIANTS = BASELINES+('short','damped','uniform','oldclock','point','cautious','blend')
ARMS = ('guarded',)+VARIANTS


def init():
    global model,data,truth,trained,net9,records
    torch.set_num_threads(1)
    data,truth = Inputs(),Targets()
    records = {(r['index'],r['mode']):r for r in read(OUT/'diagnosis.json')['frames']
               if r['lanes'] or r['links']}
    model = frozen()
    net9 = Refiner.load(V9/'precise.pt',V7/'recovery.pt')
    trained = {k:AdjustmentGate.load(OUT/(k+'.pt'),V9/'precise.pt') for k in ('uniform','point')}
    if DEST!=OUT:
        trained['cal'] = AdjustmentGate.load(OUT/'calibration/point.pt',V9/'precise.pt')


def infer(p,stream):
    pred = model.point.predict(p)
    w = stream.reentry.weight
    v6 = render(p,pred)
    if not w:
        return dict.fromkeys(ARMS,v6)
    v7 = model.estimate(p,stream.direct)
    scale = residual_weight(stream)
    arms = dict(guarded=v6,shape=predict_graph(p,pred,w,v7),gate7=predict_graph(p,pred,w,v7,True),
                early=refine(p,pred,w,v7,stream.direct,net9,True,scale))
    arms['short'] = adjust(p,pred,stream,v7,net9)
    arms['damped'] = adjust(p,pred,stream,v7,net9,gain=.5)
    arms['uniform'] = adjust(p,pred,stream,v7,net9,trained['uniform'])
    arms['oldclock'] = adjust(p,pred,stream,v7,net9,trained['point'],timing='v9')
    arms['point'] = adjust(p,pred,stream,v7,net9,trained['point'])
    arms['cautious'] = adjust(p,pred,stream,v7,net9,trained['point'],timing='cautious')
    arms['blend'] = adjust(p,pred,stream,v7,net9,trained['point'],mix=.5)
    if DEST!=OUT:
        for key,(gate,when,mix) in MORE.items():
            arms[key] = adjust(p,pred,stream,v7,net9,trained.get(gate),timing=when,mix=mix)
    for g in arms.values():
        assert g['successors']==v6['successors']
        assert [v['id'] for v in g['lanes']]==[v['id'] for v in v6['lanes']]
    return arms


def assess(c):
    auto,clear = RecoveryTopology(data.cuts,model),RecoveryTopology(data.cuts,model)
    counts,pairs,actions = defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    frames,previous,branches = [],{},{}
    for i,step,field,graph in data.clip(c):
        j = i%100
        sensor = observe(auto,step,field,graph)
        if j in (30,60):
            branches[j] = copy.deepcopy(clear)
        visible = observe(clear,step,field,graph,False)
        row = dict(at=j)
        work = [('sensor',sensor,auto,-1),('visible',visible,clear,-1)]
        for start,branch in branches.items():
            d = j-start
            if 0<=d<36:
                work.append((str(start),observe(branch,step,field,graph,d<20),branch,d))
        for mode,p,stream,d in work:
            arms = infer(p,stream)
            weight = stream.reentry.weight
            if mode=='sensor' or mode=='visible' or d<20 or d==35:
                assert not weight
            if 0<=d<20:
                assert all(l['age']>=(d+1)*.1-1.e-5 for l in p.graph['lanes'])
                if d>=15:
                    assert not p.graph['lanes'] and not p.graph['successors']
                held = arms['guarded']
                assert held['successors']==p.graph['successors']
                for a,b in zip(held['lanes'],p.graph['lanes'],strict=True):
                    assert all(a[k]==b[k] for k in ('id','center','left','right','age','support'))
            groups = group_names(mode,d) if d>=0 else (['automatic'] if mode=='sensor' else [])
            y = truth(i)
            states,packed = {},{}
            results,sets = {},{}
            for name,g in arms.items():
                if name in VARIANTS and not weight:
                    cnt,states[name],v = results['guarded']
                else:
                    cnt,states[name],v = score(g,y,True)
                    results[name] = cnt,states[name],v
                    if d>=20:
                        hits,index,dist,_ = assigned(g,y['center'].numpy())
                        assert len(hits)==cnt['half']
                        inverse = {i:j for j,i in index.items()}
                        for k,lane in enumerate(v['lanes']):
                            j = inverse.get(k)
                            lane['half'] = j in hits
                            lane['halfRef'] = j if j in hits else -1
                            if j is not None:
                                lane['distance'] = round(float(dist[k,j]),6)
                    v['weight'] = g.get('recovery_weight',0.)
                    v['residual'] = g.get('residual_weight',0.)
                    for dst,l in zip(v['lanes'],g['lanes'],strict=True):
                        if l['age']>0:
                            dst.update(prob=round(l['match_score'],3),raw=round(l['raw_match_score'],3),
                                       held=l['held'])
                        if 'supported' in l:
                            dst['mask'] = sum(1<<j for j,b in enumerate(l['supported']) if b)
                if d>=20:
                    sets[name] = ({l['halfRef'] for l in v['lanes'] if l['half']},states[name][1])
                if weight or name=='guarded':
                    checks = check_points(p,g)
                    if name!='guarded':
                        checks['mean_weight_sum'] = v['weight']
                        checks['gate_frames'] = int(weight>0)
                        checks['changed'] = sum(a['center']!=b['center'] for a,b in
                                                zip(g['lanes'],arms['guarded']['lanes'],strict=True))
                    else:
                        base_checks = checks
                elif name in VARIANTS:
                    checks = base_checks
                for group in groups:
                    counts[group,name].update(cnt)
                    actions[group,name].update(checks)
                if name not in VARIANTS or weight:
                    packed[name] = v
            if d>=20:
                for name,(h,e) in sets.items():
                    if (i,mode) in records:
                        rowcase = records[i,mode]
                        for group in groups:
                            actions[group,name].update(
                                recovered=sum(r['ref'] in h for r in rowcase['lanes']),
                                restored=sum(r['lost'] and tuple(r['ref']) in e for r in rowcase['links']),
                                retained=sum(not r['lost'] and tuple(r['ref']) in e for r in rowcase['links']))
                    for base in BASELINES:
                        old,links = sets[base]
                        delta = {base+'_lost':len(old-h),base+'_added':len(h-old),
                                 base+'_lost_edges':len(links-e),base+'_added_edges':len(e-links)}
                        for group in groups:
                            actions[group,name].update(delta)
            row[mode] = packed
            if mode=='sensor' or d>=20:
                if mode in previous:
                    temp = defaultdict(Counter)
                    continuity(previous[mode],(y,states),step,temp)
                    for name,cnt in temp.items():
                        pairs['sensor' if d<0 else 'block' if d<26 else 'handoff',name].update(cnt)
                previous[mode] = (y,states)
        row.update(ref=cm(y['center'].numpy()),links=np.argwhere((y['edges'].bool() & y['known']).numpy()).tolist())
        frames.append(row)
    with gzip.open(DEST/f'replay-{c:02d}.gz','wt',compresslevel=1) as f:
        f.write(compact(frames))
    return c,counts,pairs,actions


def evaluate():
    assert verify()==provenance()
    train = read(OUT/'training.json')
    for name,v in train['methods'].items():
        assert v['checkpoint']==digest(OUT/(name+'.pt'))
    assert train['parent']==digest(V9/'precise.pt')
    if DEST!=OUT:
        cal = read(OUT/'calibration/training.json')
        assert cal['methods']['point']['checkpoint']==digest(OUT/'calibration/point.pt')
        assert cal['parent']==train['parent']
        train['methods']['cal'] = cal['methods']['point']
    start = time.monotonic()
    total,pairs,actions = defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    clips = {}
    with mp.get_context('fork').Pool(12,initializer=init) as pool:
        for j,(c,counts,stable,a) in enumerate(pool.imap_unordered(assess,range(50)),1):
            for src,dst in [(counts,total),(stable,pairs),(a,actions)]:
                for k,cnt in src.items():
                    dst[k].update(cnt)
            clips[c] = {g:{k:report(counts[g,k]) for k in ARMS}
                        for g in SCENARIOS}
            if j%10==0:
                print(j,'clips',round(time.monotonic()-start,1),'s')
    metrics,detail,stability = {},{},{}
    for (group,arm),cnt in sorted(total.items()):
        metrics.setdefault(group,{})[arm] = report(cnt)
    for (group,arm),cnt in actions.items():
        detail.setdefault(group,{})[arm] = dict(cnt)
    for (mode,name),cnt in pairs.items():
        assert cnt['pairs']==dict(sensor=4950,block=500,handoff=1000)[mode]
        cnt.update(dict(lane_drop=cnt['drop']/cnt['previous_hit'],edge_drop=cnt['drop_edge']/cnt['previous_edge'],
                        jitter_m=cnt['motion_error']/(cnt['previous_hit']-cnt['drop'])))
        stability.setdefault(mode,{})[name] = cnt
    if DEST!=OUT:
        previous = OUT/'comparison' if DEST==OUT/'combined' else OUT
        first = read(previous/'metrics.json')['groups']
        for key,group in first.items():
            for name,item in group.items():
                assert all(item[k]==metrics[key][name][k] for k in CODES)
    prior = read(PRIOR/'metrics.json')['groups']
    assert prior.keys()==metrics.keys()
    for group,values in prior.items():
        for arm in ('guarded',)+BASELINES:
            assert all(values[arm][k]==metrics[group][arm][k] for k in CODES),(group,arm)
    for group in ('automatic','blackout'):
        for arm in VARIANTS:
            assert metrics[group][arm]==metrics[group]['guarded']
    for group in SCENARIOS:
        for arm in ARMS:
            r = metrics[group][arm]
            print(group,arm,*[r[k] for k in CODES],*[round(r[k],5) for k in ('f1','successor_recall')])
    atomic_json(DEST/'metrics.json',dict(manifest=MANIFEST,models=train['methods'],groups=metrics,
                                      continuity=stability,actions=detail))
    atomic_json(DEST/'clips.json',dict(sorted(clips.items())))
    print('PASS all V7/V9 baseline groups and independent recovery phases')


def validate(name='point'):
    arm,timing,mix = dict(**MORE,point=('point','short',1.),uniform=('uniform','short',1.),
                          cautious=('point','cautious',1.),blend=('point','short',.5),
                          oldclock=('point','v9',1.),short=(None,'short',1.))[name]
    folder = OUT/'calibration' if arm=='cal' else OUT
    if arm=='cal':
        arm = 'point'
    checked = name
    verify()
    inputs = Inputs()
    count = 0
    for c in (0,14,21,34):
        with gzip.open(DEST/f'replay-{c:02d}.gz','rt') as f:
            records = json.load(f)
        for start in (30,60):
            live = load_stream(inputs.cuts,arm=arm,folder=folder,timing=timing,mix=mix)
            for i,step,field,graph in inputs.clip(c):
                d = i%100-start
                if d>=36:
                    break
                if 0<=d<20:
                    field,graph = BLANK,EMPTY
                out = live.step(step,field,graph,occluded=np.full((64,64),0<=d<20))
                packed = records[i%100]['visible' if d<0 else str(start)]
                expected = packed.get(name,packed['guarded'])
                assert [[e['from'],e['to']] for e in out['successors']]==expected['links']
                for l,q in zip(out['lanes'],expected['lanes'],strict=True):
                    assert l['id']==q['id'] and cm(l['center'])==q['p']
                    assert cm(l['left'])==q['left'] and cm(l['right'])==q['right']
                count += 1
            assert not live.reentry.weight
    clips = read(DEST/'clips.json')
    ix = np.random.default_rng(151218).integers(0,50,(10000,50))
    comparisons = {}
    for baseline in BASELINES:
        stats = defaultdict(dict)
        for group in ('recovery','handoff','all16'):
            for arm in VARIANTS:
                if arm==baseline:
                    continue
                table = stats[group][arm] = {}
                for field in ('tp','half','true_edges'):
                    d = np.array([c[group][arm][field]-c[group][baseline][field] for c in clips.values()])
                    table[field] = dict(up=int((d>0).sum()),down=int((d<0).sum()),same=int((d==0).sum()),
                                        net=int(d.sum()),range95=np.percentile(d[ix].sum(1),[2.5,97.5]).tolist())
        comparisons[baseline] = stats
    atomic_json(DEST/'paired.json',dict(checked=checked,stream_frames=count,comparisons=comparisons,clips=comparisons['shape']))
    print('PASS 8 live streams,',count,'frames, 50-clip paired analysis')


if __name__=='__main__':
    if sys.argv[1] in ('combined','validate'):
        MORE.update(COMBINED)
    if sys.argv[1] in ('compare','combined','validate'):
        DEST = OUT/('comparison' if sys.argv[1]=='compare' else 'combined')
        DEST.mkdir(exist_ok=True)
        VARIANTS = VARIANTS+tuple(MORE)
        ARMS = ('guarded',)+VARIANTS
    if sys.argv[1] in ('evaluate','compare','combined'):
        evaluate()
    else:
        validate(*sys.argv[2:])
