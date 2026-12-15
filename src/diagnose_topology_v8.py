"""Before training, locate the recovery losses of frozen V7 relative to V5."""
import copy
from collections import defaultdict,Counter
from pathlib import Path
import multiprocessing as mp

import torch

from audit_topology_v5 import score,report,CODES
from diagnose_topology_v6 import observe,mapping
from diagnose_topology_v7 import V6,check_sources,describe
from recovery_topology import RecoveryTopology, RecoveryReadout, fuse
from temporal_topology import correct
from train_topology_v6 import BASE
from topology_v5_data import OUT,ROOT,Inputs,Targets,CKPT,MANIFEST,digest,read,atomic_json

V7 = Path('/v7')


def verify():
    inputs = check_sources()
    assert inputs==read(V7/'check.json')['inputs']
    assert digest(V7/'recovery.pt')==read(V7/'metrics.json')['checkpoint']
    return inputs


def frozen():
    return RecoveryReadout.load(BASE,V6/'point.pt',V7/'recovery.pt',digest(CKPT))


def interrupted(src,c,model):
    """Two independent branches. The first may still be recovering when the second starts."""
    clear = RecoveryTopology(src.cuts,model)
    streams = {}
    for i,step,field,graph in src.clip(c):
        j = i%100
        if j in (30,60):
            streams[j] = copy.deepcopy(clear)
        observe(clear,step,field,graph,False)
        for start,stream in streams.items():
            t = j-start-19
            if t>16:
                continue
            p = observe(stream,step,field,graph,t<=0)
            if t>0:
                yield i,start,t,p,stream


def one(c):
    model = frozen()
    totals = defaultdict(Counter)
    targets = Targets()
    out = []
    for i,start,t,p,stream in interrupted(Inputs(),c,model):
        w = stream.reentry.weight
        pred = model.point.predict(p)
        est = model.estimate(p,stream.direct) if w else None
        a = correct(model.point.base,p)
        b = fuse(p,pred,w,stream.direct,est,'shape')
        y = targets(i)
        ca,(_,ea),_ = score(a,y,False)
        cb,(_,eb),_ = score(b,y,False)
        totals[t,'supervised'].update(ca)
        totals[t,'shape'].update(cb)
        delta = Counter()
        change = describe(p,a,b,y,mapping(a,y),mapping(b,y),ea,eb,delta)
        totals[t,'diff'].update(delta)
        if t>6:
            totals[0,'diff'].update(delta)
        out.append(dict(index=i,start=start,phase=t,weight=w,changes=change))
    return totals,out


def main():
    verify()
    torch.set_num_threads(1)
    counts,frames = defaultdict(Counter),[]
    with mp.get_context('fork').Pool(10) as pool:
        for totals,rows in pool.imap(one,range(50)):
            for key,v in totals.items():
                counts[key].update(v)
            frames.extend(rows)
    prior = read(V7/'followup.json')
    for t in range(1,17):
        for k in ('supervised','shape'):
            m = report(counts[t,k])
            assert all(m[v]==prior[str(t)][k][v] for v in CODES)
        if t in (2,6,10,11,14):
            print(t,dict(counts[t,'diff']))
    assert len(frames)==1600
    print('7-16',dict(counts[0,'diff']))
    from prepare_fusion5k import base_scene
    model,_ = base_scene(CKPT)
    v7 = frozen()
    modules = dict(scene=model,image=model.encoder.image,lift=model.encoder.camera_lift,
                   temporal=model.encoder.history_match,graph=model.traffic.graph,
                   v5=v7.point.base,v6=v7.point.geometry,v7=v7.geometry)
    arch = dict(parameters={k:sum(p.numel() for p in m.parameters()) for k,m in modules.items()},
                graph=model.traffic.graph.config,odometry=model.prior,
                layers=len(model.traffic.graph.decoder.layers),epoch=read(ROOT/'fit/report.json')['best_epoch'])
    print('Architecture',arch)
    atomic_json(OUT/'diagnosis.json',dict(manifest=MANIFEST,arch=arch,
                counts={str(i):counts[i,'diff'] for i in range(17)},frames=frames))
    print('PASS V5 and V7 matched for 16 phases')


if __name__=='__main__':
    main()
