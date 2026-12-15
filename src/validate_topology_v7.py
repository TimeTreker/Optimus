"""Independent checks of paired frames, plus descriptive resampling by whole clip."""
from collections import Counter,defaultdict
import gzip
import json
from multiprocessing import get_context

import numpy as np

from topology_v5_data import OUT,read,atomic_json
from diagnose_topology_v7 import V6
from audit_topology_v7 import VARIANTS


def read_clip(folder,c):
    with gzip.open(folder/f'replay-{c:02d}.gz','rt') as f:
        return json.load(f)


def reference_hits(g):
    ids = {v['id']:v['ref'] for v in g['lanes']}
    return {r for r in ids.values() if r>=0}


def one(c):
    old,new = read_clip(V6,c),read_clip(OUT,c)
    counts = defaultdict(Counter)
    assert len(old)==len(new)==100
    for row,x in zip(old,new,strict=True):
        assert row['ref']==x['ref'] and row['links']==x['links']
        assert row['phase']==x['phase']
        for mode in ('sensor','block'):
            g = x[mode]
            for arm in ('supervised','guarded'):
                assert all(g[arm][key]==v for key,v in row[mode][arm].items())
            if mode=='sensor' or 0<=x['phase']<20:
                assert all(g.get(k,g['guarded'])==g['guarded'] for k in VARIANTS)
            if mode!='block' or x['phase']<20:
                continue
            v5,v6 = [reference_hits(g[k]) for k in ('supervised','guarded')]
            for k in VARIANTS:
                trial = g.get(k,g['guarded'])
                assert g['guarded']['links']==trial['links']
                tp = reference_hits(trial)
                n = counts[k]
                n['restored_from_49'] += len((v5-v6)&tp)
                n['retained_from_27'] += len((v6-v5)&tp)
                n['new_vs_both'] += len(tp-(v5|v6))
                n['lost_from_both'] += len((v5&v6)-tp)
                for name,val in (('supervised',v5),('guarded',v6)):
                    for key,d in (('lanes',len(tp)-len(val)),('half',trial['half']-g[name]['half']),
                                  ('links',trial['hits']-g[name]['hits'])):
                        n[name+'_'+key+'_'+('up' if d>0 else 'down' if d<0 else 'same')] += 1
    return counts


def check_live_path():
    from topology_v5_data import Inputs
    from recovery_topology import RecoveryTopology
    from train_topology_v7 import load
    from audit_topology_v5 import BLANK,cm
    from diagnose_topology_v6 import EMPTY
    model,data = load(),Inputs()
    # Use step, not the multi-arm evaluator. Check actual entrypoint on both
    # recovery starts without providing a phase or frame number to the reader.
    for c,start in [(0,30),(34,60)]:
        stream = RecoveryTopology(data.cuts,model,method='shape')
        frames = read_clip(OUT,c)
        for i,step,field,raw in data.clip(c):
            d = i%100-start
            if 0<=d<20:
                field,raw = BLANK,EMPTY
            out = stream.step(step,field,raw,occluded=np.full((64,64),0<=d<20))
            # Before the second start, the player also contains a *different*
            # interruption at 30..55. A clear prefix must not be compared with it.
            if 0<=d<26 or (d<0 and frames[i%100]['phase']==-1):
                frameset = frames[i%100]['block']
                ref = frameset.get('shape',frameset['guarded'])
                assert [[e['from'],e['to']] for e in out['successors']]==ref['links'],(c,start,i,d)
                for l,q in zip(out['lanes'],ref['lanes'],strict=True):
                    assert l['id']==q['id'] and cm(l['center'])==q['p']
                    assert cm(l['left'])==q['left'] and cm(l['right'])==q['right']
            if d==35:
                assert stream.reentry.weight==0
                break
    print('PASS direct stream through two interruptions and complete fade')


def main():
    from test_topology_v7 import tests
    tests()
    check_live_path()
    old = read(OUT/'clips.json')
    stats = defaultdict(Counter)
    with get_context('fork').Pool(8) as pool:
        for result in pool.imap(one,range(50)):
            for k,v in result.items():
                stats[k].update(v)
    ix = np.random.default_rng(151217).integers(0,50,(10000,50))
    comparisons = {}
    for v in VARIANTS:
        comparisons[v] = {}
        for k in ('supervised','guarded'):
            entry = comparisons[v][k] = {}
            for key in ('tp','half','true_edges'):
                d = np.array([a['recovery'][v][key]-a['recovery'][k][key] for a in old.values()])
                entry[key] = dict(up=int((d>0).sum()),down=int((d<0).sum()),same=int((d==0).sum()),
                                  net=int(d.sum()),range95=np.percentile(d[ix].sum(1),[2.5,97.5]).tolist())
    atomic_json(OUT/'paired.json',dict(frames=stats,clips=comparisons))
    print('PASS 5000 automatic + 2000 interrupted frames equal V6, 600 paired recovery checks')


if __name__=='__main__':
    main()
