"""V10 audit of unresolved V8 losses and V9 handoff, using unrounded assignments."""
from collections import Counter,defaultdict
from pathlib import Path
import multiprocessing as mp

import numpy as np
import torch

from audit_topology_v5 import score,match,CODES,report
from connected_recovery import predict_graph
from diagnose_topology_v8 import frozen,interrupted,V7
from diagnose_topology_v9 import verify as verify8,assigned
from precision_recovery import Refiner,refine,residual_weight
from topology_v5_data import OUT,ROOT,Inputs,Targets,read,digest,MANIFEST,atomic_json

V9 = Path('/v9')
PRIOR = V9/'timing'
CONTROL = ('shape','gate7','timed','early')


def verify():
    inputs = verify8()
    assert inputs==read(V9/'check.json')['inputs']
    train = read(V9/'training.json')
    assert train['manifest']==MANIFEST and train['parent']==digest(V7/'recovery.pt')
    assert train['methods']['precise']['checkpoint']==digest(V9/'precise.pt')
    assert train['methods']==read(PRIOR/'metrics.json')['models']
    return inputs


def split(net,translation):
    def run(z):
        valid = (z[:,48:60]>0)[:,:,None]
        d = net(z)
        shift = (d*valid).sum(1,keepdim=True)/valid.sum(1,keepdim=True).clamp_min(1)
        return shift.expand_as(d) if translation else d-shift
    return run


def control(p,stream,model,net):
    pred,w = model.point.predict(p),stream.reentry.weight
    v7 = model.estimate(p,stream.direct) if w else None
    scale = residual_weight(stream)
    arms = dict(shape=predict_graph(p,pred,w,v7),gate7=predict_graph(p,pred,w,v7,True))
    arms['timed'] = refine(p,pred,w,v7,stream.direct,None)
    for k,n in [('early',net),('translate',split(net,True)),('local',split(net,False))]:
        arms[k] = refine(p,pred,w,v7,stream.direct,n,True,scale) if scale else arms['timed']
    return arms


def analyze(c):
    inputs,truth,model = Inputs(),Targets(),frozen()
    net = Refiner.load(V9/'precise.pt',V7/'recovery.pt')
    changes = defaultdict(list)
    for item in read(V9/'export.json')['changes']:
        if item['clip']==c and item['lost'] and not item['early']:
            changes[item['at'],int(item['mode'])].append(item)
    samples = read(ROOT/'samples.json')
    rows,counts = [],defaultdict(Counter)
    for i,start,t,p,stream in interrupted(inputs,c,model):
        arms = control(p,stream,model,net)
        y = truth(i)
        ref = y['center'].numpy()
        ids = [l['id'] for l in arms['shape']['lanes']]
        slots = {v['id']:q for q,v in enumerate(p.graph['lanes'])}
        half,one,edges = {},{},{}
        for k,g in arms.items():
            assert ids==[l['id'] for l in g['lanes']]
            assert g['successors']==arms['shape']['successors']
            cnt,(_,hits),_ = score(g,y,False)
            counts[t,k].update(cnt)
            half[k] = assigned(g,ref)
            assert cnt['half']==len(half[k][0])
            a,b,d = match(half[k][3].astype('f4'),ref)
            one[k] = {int(j):int(q) for q,j in zip(a,b)}
            edges[k] = set((int(u),int(v)) for u,v in hits)
        def measure(q,j):
            idx = slots[ids[q]]
            x = p.x[idx]
            a,b = half['shape'][3][q],half['early'][3][q]
            tangent = np.gradient(ref[j].astype(float),axis=0)
            tangent /= np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1.e-8)
            def err(z,ax):
                return np.abs(((z-ref[j])*ax).sum(1)).mean()
            normal = tangent[:,::-1]*[-1,1]
            return dict(ref=j,id=ids[q],age=round(float(x[62])*1.5,3),
                        linked=bool(x[70]+x[71]),support=int((x[48:60]>0).sum()),
                        confidence=float(x[60]),strength=float(x[48:60].mean()),agreement=float(x[65]),
                        xy_change=(b-a).mean(0).tolist(),point_shift=np.linalg.norm(b-a,axis=1).tolist(),
                        along=float(err(b,tangent)-err(a,tangent)),lateral=float(err(b,normal)-err(a,normal)),
                        distance={k:float(h[2][q,j]) for k,h in half.items()})
        lanes,links = [],[]
        for item in changes[i%100,start]:
            j = item['ref']
            q = half['shape'][1][j]
            assert ids[q]==item['id'] and j in half['shape'][0] and j not in half['early'][0]
            info = measure(q,j)
            info['distance']['adaptive'] = item['distance']['adaptive']
            info.update(hits={k:j in h[0] for k,h in half.items()},
                        reason='distance' if info['distance']['early']>.5 else 'reassigned')
            lanes.append(info)
        if t>=7:
            for uv in sorted(edges['shape']^edges['early']):
                lost = uv in edges['shape']
                hit,miss = ('shape','early') if lost else ('early','shape')
                endpoints = []
                for j in uv:
                    q = one[hit][j]
                    info = measure(q,j)
                    status = 'kept' if one[miss].get(j)==q else 'swapped' if j in one[miss] else 'miss'
                    info.update(status=status,over=info['distance'][miss]>1.)
                    endpoints.append(info)
                links.append(dict(ref=list(uv),lost=lost,endpoints=endpoints,
                             hits={k:uv in e for k,e in edges.items()}))
        rows.append(dict(clip=c,index=i,frame=samples[i]['frame'],at=i%100,mode=str(start),phase=t,
                         residual=residual_weight(stream),weight=stream.reentry.weight,lanes=lanes,links=links,
                         half_lost=len(half['shape'][0]-half['early'][0]),
                         half_added=len(half['early'][0]-half['shape'][0])))
    return rows,counts


def main():
    verify()
    torch.set_num_threads(1)
    rows,counts = [],defaultdict(Counter)
    with mp.get_context('fork').Pool(10) as pool:
        for items,totals in pool.imap(analyze,range(50)):
            rows.extend(items)
            for k,v in totals.items():
                counts[k].update(v)
    prior = read(PRIOR/'metrics.json')['groups']
    phases = []
    assert len(rows)==1600
    for t in range(1,17):
        block = [r for r in rows if r['phase']==t]
        lanes = [v for r in block for v in r['lanes']]
        links = [v for r in block for v in r['links']]
        metrics = {k:report(counts[t,k]) for k in (*CONTROL,'translate','local')}
        for k in CONTROL:
            assert all(prior[f'phase-{t+19}'][k][f]==metrics[k][f] for f in CODES)
        lost = sum(v['lost'] for v in links)
        if t>=7:
            assert len(links)-2*lost==metrics['early']['true_edges']-metrics['shape']['true_edges']
        phases.append(dict(t=t,unresolved=len(lanes),lost=lost,gained=len(links)-lost,metrics=metrics))
        print(t,len(lanes),lost,len(links)-lost)
    assert sum(v['unresolved'] for v in phases)==22
    assert sum(v['lost']-v['gained'] for v in phases)==2
    atomic_json(OUT/'diagnosis.json',dict(manifest=MANIFEST,phases=phases,frames=rows))
    print('PASS 1600 frames, 22 unresolved references, every changed edge and both endpoints')


if __name__=='__main__':
    main()
