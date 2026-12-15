"""Trace per-reference and per-edge differences before fitting any recovery model."""
import copy
import multiprocessing as mp
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from audit_topology_v5 import score, report, CODES
from diagnose_topology_v6 import verify, observe, mapping
from point_topology import PointReadout, render
from temporal_topology import TemporalTopology, correct
from topology_v5_data import OUT, ROOT, CKPT, Inputs, Targets, MANIFEST, digest, read, atomic_json
from train_topology_v6 import BASE

V6 = Path('/v6')
STEPS = ('supervised', 'mask', 'points', 'guarded')
FIELDS = ('tp','half','true_edges','pred')


def check_sources():
    sig = verify()
    train = read(V6/'training.json')
    assert sig == read(V6/'check.json')['inputs']
    assert digest(V6/'point.pt') == train['checkpoint'] == read(V6/'metrics.json')['checkpoint']
    assert train['base'] == digest(BASE)
    return sig


def load_model():
    return PointReadout.load(BASE, V6/'point.pt', digest(CKPT))


def describe(p, first, second, y, a, b, links_a, links_b, cnt):
    source = {l['id']:i for i,l in enumerate(p.graph['lanes'])}
    old, new = [{v['id']:v for v in g['lanes']} for g in (first,second)]
    edges = [{(e['from'],e['to']) for e in g['successors']} for g in (first,second)]
    cnt['deleted_edges'] += len(edges[0]-edges[1])
    cnt['inserted_edges'] += len(edges[1]-edges[0])
    cnt['filtered'] += len(old.keys()-new.keys())
    cnt['reinstated'] += len(new.keys()-old.keys())
    cnt['swapped'] += sum(a[r]!=b[r] for r in a.keys() & b.keys())
    changes = {}
    for mode,x,z,before,after,u,v in [('lost',a,b,old,new,links_a,links_b),
                                     ('gained',b,a,new,old,links_b,links_a)]:
        lanes,links = [],[]
        for r in sorted(x.keys()-z.keys()):
            uid = x[r]
            j = source[uid]
            ref = y['center'][r].numpy()
            def distance(lane):
                return float(np.linalg.norm(np.asarray(lane['center'],'f4')-ref,axis=-1).mean())
            d = distance(after[uid]) if uid in after else None
            reason = 'absent' if d is None else ('over_1m' if d>1 else 'reassigned')
            lane = before[uid]
            kind = 'history' if lane['age'] else 'current'
            support = int((p.history_weight[j]>0).sum())
            keys = int(lane['keys'])
            for key in ('lanes',reason,kind,'keys_'+str(keys),'supported' if support else 'unsupported'):
                cnt[mode+'_'+key] += 1
            lanes.append(dict(ref=r,id=uid,origin=kind,reason=reason,d_hit=distance(lane),
                              d_other=d,keys=keys,supported=support,age=float(lane['age'])))
        for s,t in sorted(u-v):
            missing = [i for i in (s,t) if i not in z]
            why = 'endpoint_missing' if missing else 'endpoint_swapped'
            if not missing and (x[s],x[t])==(z[s],z[t]):
                why = 'link_changed'
            cnt[mode+'_edges'] += 1
            cnt[mode+'_'+why] += 1
            links.append(dict(ref=[s,t],matched=[x[s],x[t]],other=[z.get(s),z.get(t)],reason=why))
        changes[mode] = dict(lanes=lanes,edges=links)
    return changes


def investigate(i, p, model, y, totals, phase):
    pred = model.predict(p)
    g = dict(supervised=correct(model.base,p),
             mask=render(p,replace(pred,point_delta=pred.old_delta),calibrate=False,guard=False),
             points=render(p,pred,calibrate=False,guard=False), guarded=render(p,pred))
    metrics,ids,links = {},{},{}
    for k,arm in g.items():
        count,(_,links[k]),_ = score(arm,y,False)
        totals[phase,k].update(count)
        ids[k] = mapping(arm,y)
        metrics[k] = {key:report(count)[key] for key in FIELDS}
    changes = {}
    for label,l,r in [('overall','supervised','guarded'),('mask','supervised','mask'),
                      ('geometry','mask','points'),('calibration','points','guarded')]:
        changes[label] = describe(p,g[l],g[r],y,ids[l],ids[r],links[l],links[r],totals[phase,label+'_diff'])
    return dict(index=i,at=i%100,clip=i//100,phase=phase,metrics=metrics,changes=changes,
                active=int(p.history_weight.any(1).sum()),history=int((p.x[:,62]>0).sum()))


def one(c):
    totals = defaultdict(Counter)
    data,truth,model = Inputs(),Targets(),load_model()
    clear = TemporalTopology(data.cuts)
    records = []
    for i,step,field,graph in data.clip(c):
        j = i%100
        if j in (30,60):
            branch,start = copy.deepcopy(clear),j
        observe(clear,step,field,graph,False)
        if j<30 or j-start>=26:
            continue
        d = j-start
        p = observe(branch,step,field,graph,d<20)
        if d>=20:
            records.append(investigate(i,p,model,truth(i),totals,d-19))
        if j==85:
            break
    return totals,records


def main():
    check_sources()
    torch.set_num_threads(1)
    summaries,rows = defaultdict(Counter),[]
    samples = read(ROOT/'samples.json')
    with mp.get_context('fork').Pool(12) as pool:
        for totals,records in pool.imap(one,range(50)):
            for k,v in totals.items():
                summaries[k].update(v)
                summaries[0,k[1]].update(v)
            for row in records:
                row['frame'] = samples[row['index']]['frame']
                rows.append(row)
    assert len({r['index'] for r in rows})==600
    prev = read(V6/'metrics.json')['groups']
    counts = {}
    for t in [1,2,3,4,5,6,0]:
        group = 'phase-'+str(t+19) if t else 'recovery'
        entry = counts[group] = {}
        for arm in STEPS:
            m = report(summaries[t,arm])
            assert all(m[k]==prev[group][arm][k] for k in CODES)
            entry[arm] = {k:m[k] for k in FIELDS}
        for k in ('overall','mask','geometry','calibration'):
            entry[k+'_diff'] = summaries[t,k+'_diff']
        diff = entry['overall_diff']
        assert diff['lost_lanes']-diff['gained_lanes']==entry['supervised']['tp']-entry['guarded']['tp']
        assert diff['lost_edges']-diff['gained_edges']==entry['supervised']['true_edges']-entry['guarded']['true_edges']
        print(group,dict(diff))
    print('Recovery changes',counts['recovery'])
    atomic_json(OUT/'diagnosis.json',dict(manifest=MANIFEST,counts=counts,frames=rows))
    print('PASS 600 recovery frames, 4 arms, all six phases')


if __name__=='__main__':
    main()
