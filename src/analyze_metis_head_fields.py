"""Offline 2^3 counterfactuals on shared query indices. No training, ranking or model writes."""
from collections import Counter
from itertools import permutations
import multiprocessing as mp
import numpy as np
import torch

from train_metis_head_b import OUT, WEB, read, atomic_json, digest, groups, source
from predict_metis_heads import ARMS, manifests
from score_metis_v2 import measure, report

PAIRS=(('pooled','joint'),('joint','memory'))
STATS=('tp','half','true_edges','fp_known','pred','repeated','target_lanes','target_edges','frames')
CHANNELS=('geometry','confidence','edges')


def subsets(raw, left, right, target):
    # No query re-ordering in either comparison. Re-run the reference assignment
    # after changing any combination of fields. Labels stay in the scorer.
    options=(left,right)
    selected=[np.flatnonzero(raw[h]['confidence']>=.35) for h in options]
    graph=[np.unpackbits(raw[h]['edges'],axis=1).astype(bool) for h in options]
    for mask in range(8):
        idx=selected[(mask>>1)&1]
        q=raw[options[mask&1]]['center'][idx]
        g=graph[(mask>>2)&1][np.ix_(idx,idx)]
        yield measure(q,g,np.arange(len(q)),*target)[0]


def clip(job):
    name,tag,indices=job
    count,geom,links=tables[name]
    with np.load(OUT/'predictions'/(tag+'.npz')) as data:
        assert np.array_equal(indices,data['ids'])
        normal=data['normal']
    assert normal.shape==(len(ARMS),len(indices))
    result={}
    for first,second in PAIRS:
        a,b=ARMS.index(first),ARMS.index(second)
        q=normal['center'][[a,b]]
        present=normal['confidence'][[a,b]]>=.35
        both=present.all(axis=0)
        displacement=np.linalg.norm(q[1]-q[0],axis=-1).mean(-1)[both]
        active=Counter(both=int(both.sum()),added=int((present[1]&~present[0]).sum()),
                       removed=int((present[0]&~present[1]).sum()))
        counts=[Counter() for _ in range(8)]
        for j,i in enumerate(indices):
            n=int(count[i])
            y=geom[i,:n,0].astype('f4')
            known,positive=links[i,:,:n,:n].astype(bool)
            for k,c in enumerate(subsets(normal[:,j],a,b,(y,known,known&positive))):
                counts[k].update(c)
        result[first+'-'+second]=(counts,displacement,active)
    return result


def effects(scores):
    # Average marginal count changes across all six orders (Shapley values).
    out={k:Counter() for k in CHANNELS}
    for order in permutations(range(3)):
        mask=0
        for bit in order:
            nxt=mask|(1<<bit)
            for field in STATS:
                out[CHANNELS[bit]][field]+=scores[nxt][field]-scores[mask][field]
            mask=nxt
    for field in STATS:
        assert sum(c[field] for c in out.values())==6*(scores[7][field]-scores[0][field])
    return {k:{f:round(n/6,5) for f,n in c.items()} for k,c in out.items()}


def main():
    global tables
    torch.set_num_threads(1)
    names=('held','fresh','old')
    tables={n:tuple(source(n)(key) for key in ('lane_count','lane_geometry','lane_links')) for n in names}
    parts=groups()
    result=dict(predictions=digest(OUT/'predicted.json'),channels=CHANNELS)
    with mp.get_context('fork').Pool(8) as pool:
        for name in names:
            jobs=[(name,tag,indices) for tag,indices,*_ in manifests(name,parts)]
            results=pool.map(clip,jobs)
            result[name]={}
            for l,r in PAIRS:
                namepair=l+'-'+r
                scores=[Counter() for _ in range(8)]
                stats=Counter()
                shifts=[]
                for item in results:
                    counts,displacement,active=item[namepair]
                    shifts.append(displacement)
                    for score,c in zip(scores,counts):
                        score.update(c)
                    stats.update(active)
                med,p95=np.percentile(np.concatenate(shifts)*100,[50,95])
                assert scores[0]['pred']==stats['both']+stats['removed']
                assert scores[7]['pred']==stats['both']+stats['added']
                assert scores[0]['frames']==scores[7]['frames']==dict(held=9857,fresh=12804,old=5000)[name]
                result[name][namepair]=dict(stats,median_cm=float(med),p95_cm=float(p95),
                                             scores=[report(c) for c in scores],effects=effects(scores))
                print(name,namepair,med,p95,[c['true_edges'] for c in scores])
    atomic_json(OUT/'field-effects.json',result)


if __name__=='__main__':
    main()
