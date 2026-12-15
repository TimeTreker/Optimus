"""Offline attribution of V5 losses at the two one-second blackout checkpoints."""
import copy
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from audit_topology_v5 import BLANK, match, score
from temporal_topology import TemporalTopology, TopologyHead, correct
from topology_v5_data import Inputs, Targets, OUT, MANIFEST, read, digest, atomic_json

V5 = Path('/v5')
EMPTY = dict(lanes=[], successors=[])
HEADS = ('supervised', 'temporal')


def verify():
    sig = read(OUT/'check.json')['inputs']
    old = read(V5/'paired/metrics.json')
    assert sig == read(V5/'check.json')['inputs'] and old['manifest'] == MANIFEST
    for key in HEADS:
        assert digest(V5/(key+'.pt')) == old['models'][key]
    return sig


def observe(stream, step, field, raw, block=None):
    if block:
        field, raw = BLANK, EMPTY
    mask = None if block is None else np.full((64,64), block)
    return stream.observe(step, field, raw, occluded=mask)


def mapping(g,y):
    lanes = g['lanes']
    q = np.asarray([l['center'] for l in lanes],'f4').reshape(-1,12,2)
    a,b,_ = match(q,y['center'].numpy())
    return {int(j):lanes[i]['id'] for i,j in zip(a,b)}


def trace_change(first, second, y, tag, counts):
    # Count references, not ID swaps. A lost reference may have changed partners
    # even though its original lane was still within the matching radius.
    a,b = mapping(first,y),mapping(second,y)
    by_id = {l['id']:l for l in second['lanes']}
    outcomes = {}
    for ref in a.keys()-b.keys():
        v = by_id.get(a[ref])
        if v is None:
            reason = 'removed'
        else:
            err = np.linalg.norm(np.asarray(v['center'],'f4')-y['center'][ref].numpy(),axis=1).mean()
            reason = 'over_1m' if err>1. else 'reassigned'
        counts[tag+'_'+reason] += 1
        outcomes[ref] = [a[ref],reason]
    counts[tag+'_gained'] += len(b.keys()-a.keys())
    counts[tag+'_lost'] += len(outcomes)
    return dict(lost=outcomes,gained=sorted(b.keys()-a.keys()))


def diagnose(p, head, y, cnt):
    base = p.graph
    geometry = correct(head,p,geometry_only=True)
    full = correct(head,p)
    kept = {l['id'] for l in full['lanes']}
    removed = {l['id'] for l in base['lanes']}-kept
    protected = {e[k] for e in full['successors'] for k in ('from','to')}
    assert not (protected & removed)
    filtered = dict(base,lanes=[l for l in base['lanes'] if l['id'] in kept])
    for name,g in [('base',base),('geometry',geometry),('filter_only',filtered),('full',full)]:
        metrics = score(g,y,False)[0]
        for k in ('matched_lanes','predicted_lanes','half','true_edges'):
            cnt[name+'_'+k] += metrics[k]
    a = trace_change(base,geometry,y,'move',cnt)
    b = trace_change(geometry,full,y,'filter',cnt)
    hit = set(mapping(base,y).values())
    hit_after = set(mapping(geometry,y).values())
    records = []
    for i,(old,new) in enumerate(zip(base['lanes'],geometry['lanes'],strict=True)):
        uid = old['id']
        assert old['age'] >= .99999
        if 'match_score' not in new:
            continue
        s = new['match_score']
        support = p.history_weight[i]
        motion = np.linalg.norm(np.subtract(new['center'],old['center']),axis=-1)
        cnt['active'] += 1
        cnt['active_hit'] += int(uid in hit)
        cnt['score_sum'] += s
        cnt['unsupported'] += int((support==0).sum())
        cnt['moved_without_support'] += int(((support==0)&(motion>1.e-6)).sum())
        cnt['removed_base_hits'] += int(uid in removed and uid in hit)
        cnt['removed_geometry_hits'] += int(uid in removed and uid in hit_after)
        cnt['removed_score'] += s if uid in removed else 0
        records.append(dict(id=uid,age=round(old['age'],3),score=round(s,5),supported=int((support>0).sum()),
                            mean_support=float(support.mean()),mean_shift_m=float(motion.mean()),
                            before=uid in hit,after_move=uid in hit_after,removed=uid in removed,
                            connected=uid in protected))
    return dict(geometry=a,filtering=b,active=records)


def one(c):
    totals = {name:Counter() for name in HEADS}
    cases = []
    src,truth = Inputs(),Targets()
    scene = read(OUT/'check.json')['inputs']['checkpoint']
    heads = {k:TopologyHead.load(V5/(k+'.pt'),scene) for k in HEADS}
    clear = TemporalTopology(src.cuts)
    for i,step,field,graph in src.clip(c):
        j = i%100
        if j in (30,60):
            start,branch = j,copy.deepcopy(clear)
        observe(clear,step,field,graph,False)
        if j<30 or j-start>=10:
            continue
        p = observe(branch,step,field,graph,True)
        if j-start==9:
            cases.append(dict(index=i, **{k:diagnose(p,h,truth(i),totals[k]) for k,h in heads.items()}))
        if j==69:
            break
    with np.load(V5/f'clip-{c:02d}.npz') as data:
        x = data['nodes']
        # Columns 62 and 72 are V5 age / 1.5 and blocked fraction.
        age = np.rint(x[:,62]*15).astype(int)
        train = Counter(rows=len(x),history=int((age>0).sum()),older=int((age>=10).sum()),
                        all_masked=int((x[:,72]==1).sum()),older_masked=int(((age>=10)&(x[:,72]==1)).sum()))
    return totals,cases,train


if __name__=='__main__':
    verify()
    torch.set_num_threads(1)
    sums = {name:Counter() for name in HEADS}
    rows,train = [],Counter()
    with mp.get_context('fork').Pool(12) as pool:
        for totals,cases,exposure in pool.imap(one,range(50)):
            rows.extend(cases)
            train.update(exposure)
            for k,v in totals.items():
                sums[k].update(v)
    print('V5 training exposure',train)
    assert len(rows)==100
    prev = read(V5/'paired/metrics.json')['groups']['phase-9']
    for k,cnt in sums.items():
        for prefix,name in [('base','protected'),('full',k)]:
            for key,metric in [('matched_lanes','tp'),('predicted_lanes','pred'),('half','half'),('true_edges','true_edges')]:
                assert cnt[prefix+'_'+key]==prev[name][metric]
        print(k,dict(cnt))
    atomic_json(OUT/'diagnosis.json',dict(manifest=MANIFEST,training=train,counts=sums,frames=rows))
