"""Secondary follow-up after frame six. No tuning, no change to the paired protocol."""
from collections import Counter,defaultdict
import copy
import multiprocessing as mp

import torch

from audit_topology_v5 import score,report,CODES
from diagnose_topology_v6 import observe
from diagnose_topology_v7 import check_sources
from point_topology import render
from recovery_topology import RecoveryTopology, fuse
from temporal_topology import correct
from topology_v5_data import Inputs,Targets,OUT,read,atomic_json,digest
from train_topology_v7 import load

METHODS = ('supervised','guarded','shape')


def one(c):
    model,data,truth = load(),Inputs(),Targets()
    counts,weights = defaultdict(Counter),defaultdict(list)
    clear = RecoveryTopology(data.cuts,model)
    for i,step,field,graph in data.clip(c):
        j = i%100
        if j in (30,60):
            # The two independent branches overlap in the extended follow-up.
            if j==30:
                streams = {}
            streams[j] = copy.deepcopy(clear)
        observe(clear,step,field,graph,False)
        if j<30:
            continue
        for start,stream in streams.items():
            t = j-start-19
            if t>16:
                continue
            p = observe(stream,step,field,graph,t<=0)
            if t<=0:
                continue
            w = stream.reentry.weight
            weights[t].append(w)
            pred = model.point.predict(p)
            est = model.estimate(p,stream.direct) if w else None
            graphs = dict(supervised=correct(model.point.base,p),guarded=render(p,pred),
                          shape=fuse(p,pred,w,stream.direct,est,'shape'))
            if t==16:
                assert not w and graphs['guarded']==graphs['shape']
            y = truth(i)
            for k,g in graphs.items():
                cnt,_,_ = score(g,y,False)
                counts[t,k].update(cnt)
                if t>6:
                    counts[0,k].update(cnt)
    return counts,weights


def main():
    check_sources()
    prior = read(OUT/'metrics.json')
    assert prior['checkpoint']==digest(OUT/'recovery.pt')
    torch.set_num_threads(1)
    counts,weights = defaultdict(Counter),defaultdict(list)
    with mp.get_context('fork').Pool(10) as pool:
        for totals,gates in pool.imap(one,range(50)):
            for k,v in totals.items():
                counts[k].update(v)
            for t,w in gates.items():
                weights[t].extend(w)
    out = {}
    for t in [*range(1,17),0]:
        key = str(t) if t else '7-16'
        out[key] = {k:report(counts[t,k]) for k in METHODS}
        if t:
            assert len(weights[t])==100
            out[key]['weight_mean'] = sum(weights[t])/len(weights[t])
        if 1<=t<=6:
            for k in METHODS:
                r = prior['groups'][f'phase-{19+t}'][k]
                assert all(out[key][k][a]==r[a] for a in CODES)
        print(key,round(out[key].get('weight_mean',0),3),*[tuple(out[key][k][v] for v in ('tp','half','true_edges')) for k in METHODS])
    atomic_json(OUT/'followup.json',out)
    print('PASS original six phases, independent overlapping windows, return to V6 at 1.5 s')


if __name__=='__main__':
    main()
