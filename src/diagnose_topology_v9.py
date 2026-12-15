"""Recompute each half-metre hit from float geometry before any V9 training."""
from collections import Counter,defaultdict
from pathlib import Path
import multiprocessing as mp

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from audit_topology_v5 import score, CODES, report
from connected_recovery import predict_graph
from diagnose_topology_v8 import frozen,interrupted,verify as verify7,V7
from train_topology_v8 import load_stream as head8
from topology_v5_data import OUT,ROOT,Inputs,Targets,read,digest,MANIFEST,atomic_json

V8 = Path('/v8')
NAMES = ('shape','continued','paired','gate7','adaptive')


def verify():
    inputs = verify7()
    assert inputs==read(V8/'check.json')['inputs']==read(OUT/'check.json')['inputs']
    meta = read(V8/'training.json')
    assert meta['manifest']==MANIFEST and meta['parent']==digest(V7/'recovery.pt')
    for name,m in meta['methods'].items():
        assert m['checkpoint']==digest(V8/(name+'.pt'))
    return inputs


def assigned(g,target):
    lanes = g['lanes']
    points = np.asarray([l['center'] for l in lanes],float).reshape(-1,12,2)
    d = np.linalg.norm(points[:,None]-target[None],axis=-1).mean(-1)
    a,b = linear_sum_assignment(d)
    idx = {int(j):int(i) for i,j in zip(a,b)}
    hits = {j for j,i in idx.items() if d[i,j]<=.5}
    return hits,idx,d,points


def describe(p,graphs,ref):
    tables = {k:assigned(g,ref) for k,g in graphs.items()}
    a,b = tables['shape'],tables['adaptive']
    ids = [l['id'] for l in graphs['shape']['lanes']]
    assert all(ids==[l['id'] for l in g['lanes']] and
               g['successors']==graphs['shape']['successors'] for g in graphs.values())
    slots = {l['id']:i for i,l in enumerate(p.graph['lanes'])}
    changes = []
    for j in sorted(a[0]^b[0]):
        lost = j in a[0]
        hit,miss = (a,b) if lost else (b,a)
        i = hit[1][j]
        q = slots[ids[i]]
        u,v = a[3][i],b[3][i]
        tangent = np.gradient(ref[j].astype(float),axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1.e-8)
        normal = tangent[:,::-1]*[-1,1]
        def err(z,axis):
            return float(np.abs(((z-ref[j])*axis).sum(1)).mean())
        along = err(v,tangent)-err(u,tangent)
        lateral = err(v,normal)-err(u,normal)
        strength = p.history_weight[q]
        changes.append(dict(ref=j,id=ids[i],lost=lost,reason='distance' if miss[2][i,j]>.5 else 'reassignment',
                            swapped=miss[1].get(j)!=i,age=float(p.x[q,62]*1.5),support=int((strength>0).sum()),
                            linked=bool(p.x[q,70:72].sum()>0),agreement=float(p.x[q,65]),
                            strength=float(strength.mean()),along=along,lateral=lateral,
                            mean_shift=float(np.linalg.norm(v-u,axis=1).mean()),
                            distance={k:float(t[2][i,j]) for k,t in tables.items()},
                            hits={k:j in t[0] for k,t in tables.items()}))
    return changes


def clip(c):
    x,y = Inputs(),Targets()
    model = frozen()
    heads = {k:head8(x.cuts,k,V8).recovery for k in ('continued','paired')}
    totals = defaultdict(Counter)
    rows = []
    for i,start,t,p,stream in interrupted(x,c,model):
        w = stream.reentry.weight
        pred = model.point.predict(p)
        estimates = {k:h.estimate(p,stream.direct) if w else None for k,h in dict(shape=model,**heads).items()}
        graphs = {k:predict_graph(p,pred,w,estimates[{'adaptive':'paired','gate7':'shape'}.get(k,k)],
                                  k in ('adaptive','gate7')) for k in NAMES}
        target = y(i)
        changes = describe(p,graphs,target['center'].numpy())
        counts = {}
        for k,g in graphs.items():
            cnt,_,_ = score(g,target,False)
            totals[t,k].update(cnt)
            counts[k] = int(cnt['half'])
        assert sum(-1 if row['lost'] else 1 for row in changes)==counts['adaptive']-counts['shape']
        rows.append(dict(index=i,start=start,phase=t,w=w,half=counts,changes=changes))
    return rows,totals


def summarize(rows):
    c = Counter()
    for row in rows:
        delta = row['half']['adaptive']-row['half']['shape']
        c['up' if delta>0 else 'down' if delta<0 else 'equal']+=1
        for k,v in row['half'].items():
            c[k]+=v
        for e in row['changes']:
            tag = 'lost' if e['lost'] else 'gained'
            c[tag]+=1
            c[tag+'_'+e['reason']]+=1
            if e['swapped']:
                c[tag+'_swapped']+=1
            c[tag+('_history' if e['age']>0 else '_fresh')]+=1
            c[tag+('_linked' if e['linked'] else '_isolated')]+=1
            c[tag+('_full' if e['support']==12 else '_partial')]+=1
            c[tag+('_along' if abs(e['along'])>abs(e['lateral']) else '_lateral')]+=1
            if max(abs(e['distance'][k]-.5) for k in ('shape','adaptive'))<=.05:
                c[tag+'_near']+=1
    return dict(c)


def main():
    verify()
    torch.set_num_threads(1)
    prior = read(V8/'metrics.json')['groups']
    totals,frames = defaultdict(Counter),[]
    with mp.get_context('fork').Pool(10) as pool:
        for rows,counts in pool.imap(clip,range(50)):
            for k,v in counts.items():
                totals[k].update(v)
            frames.extend(rows)
    assert len(frames)==1600
    phases = []
    for t in range(1,17):
        for k in NAMES:
            result = report(totals[t,k])
            assert all(prior[f'phase-{t+19}'][k][f]==result[f] for f in CODES)
        q = summarize([r for r in frames if r['phase']==t])
        phases.append(q)
        print(t,*(q.get(k,0) for k in (*NAMES,'lost','gained')))
    all16 = summarize(frames)
    assert all16['shape']-all16['adaptive']==34
    print(all16)
    atomic_json(OUT/'diagnosis.json',dict(manifest=MANIFEST,phases=phases,all16=all16,frames=frames))


if __name__=='__main__':
    main()
