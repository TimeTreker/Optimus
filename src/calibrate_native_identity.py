"""Dev-only calibration of assignment stability, with the native models frozen."""
from collections import Counter,defaultdict
from dataclasses import replace
import multiprocessing as mp
import numpy as np
import torch
import report_metis_native as main
from score_metis_v2 import measure,report
from decode_metis_v7 import Tracks
from prepare_metis_native import ROOT,OUT,SIZES,groups,read,digest,atomic_json
from metis_head_fusion import quality

# Confidence, minimum separation of an instance, gain and association coordinates.
# The zero-gain fallback keeps all V7-H geometry and IDs.
POLICIES=[(0.,0.,0.,False),(0.,0.,1.,False),(0.,0.,1.,True)]
POLICIES+=[(confidence,separation,strength,True) for confidence,separation in
           [(0.,1.),(0.,2.),(.35,1.),(.5,1.),(.7,1.),(.85,1.),(.9,2.),(.95,2.)]
           for strength in (1.,.5)]


def guarded(view,ref,signal,raw,settings):
    confidence,separation,strength,_=settings
    if not strength:
        return ref
    use=signal.trust>=confidence
    if separation and len(use)>1:
        for q in (view.q,raw.q):
            d=np.linalg.norm(q[:,None]-q[None],axis=-1).mean(-1)
            np.fill_diagonal(d,np.inf)
            use &= d.min(1)>=separation
    q=np.where(use[:,None,None],ref.q+strength*(raw.q-ref.q),ref.q)
    # When an endpoint is protected, only keep a new edge if both ends were eligible.
    ok=use[:,None]&use[None,:]
    return replace(raw,q=q,links=ref.links|(ok&raw.links),memory=ref.memory|(ok&raw.memory))


def setup():
    global chosen,nets
    main.load_previous()
    folder=ROOT/'fit'
    chosen=read(folder/'chosen.json')
    nets={n:(n,main.restore(folder,n,chosen['epoch']),False) for n in SIZES}


def evaluate(e):
    idx=e['index']
    assert e['split']==2
    with np.load(OUT/'predictions'/f'path-{idx}.npz') as rec:
        pose,ids=rec['pose'],rec['ids']
    previous={}
    trackers={}
    total=defaultdict(Counter)
    for cut,j,view,ref,track,factor,hidden,records in main.streams('dev',idx,pose,nets):
        if cut!=-1:
            continue
        outputs={}
        for n,signal in records.items():
            raw=main.decode(view,ref,signal,factor,hidden,chosen['config'])
            for number,policy in enumerate(POLICIES):
                key=n,number
                v=guarded(view,ref,signal,raw,policy)
                if policy[-1]:
                    if key not in trackers:
                        trackers[key]=Tracks(main.mode)
                    ids_now=trackers[key].publish(replace(view,q=v.q),pose[j])
                else:
                    ids_now=track
                outputs[key]=(v,ids_now)
        i=ids[j]
        cnt,geo,link,_=archive
        m=int(cnt[i])
        known,pos=link[i,:,:m,:m].astype(bool)
        target=geo[i,:m,0].astype('f4'),known,pos&known
        for key,(v,tracks) in outputs.items():
            c,previous[key]=measure(v.q,v.links,tracks,*target,previous.get(key),pose[j])
            total[key].update(c)
    return total


def calibrate():
    global archive
    torch.set_num_threads(1)
    setup()
    archive=main.score.inputs('dev')
    entries=groups()['dev']
    totals=defaultdict(Counter)
    with mp.get_context('fork').Pool(12) as pool:
        for j,table in enumerate(pool.imap(evaluate,entries)):
            for key,c in table.items():
                totals[key].update(c)
            if j%10==0:
                print('开发集身份复核',j+1,len(entries))
    baseline=chosen['baseline']['auto']
    candidates=[]
    def valid(a):
        return (a['switches']<=baseline['switches'] and a['stable_rate']>=baseline['stable_rate']
                and a['half']>=baseline['half'] and a['tp']>=baseline['tp']
                and a['true_edges']>=baseline['true_edges'] and a['edge_precision']>=baseline['edge_precision']-.002)
    for j,policy in enumerate(POLICIES):
        arms=[report(totals[n,j]) for n in SIZES]
        if not j:
            assert all(a['switches']==baseline['switches'] and a['tp']==baseline['tp'] for a in arms)
        keep=all(valid(a) for a in arms)
        candidates.append(dict(policy=policy,arms=arms,valid=keep,score=sum(quality(a) for a in arms)))
        print(j,policy,keep,[[a[k] for k in ('tp','half','true_edges','switches')] for a in arms])
    best=max((row for row in candidates if row['valid']),key=lambda c:c['score'])
    print('共同保护配置',best['policy'])
    atomic_json(ROOT/'fit'/'identity.json',dict(chosen=best,options=candidates,baseline=baseline,
                                               source=digest(ROOT/'fit'/'chosen.json')))


if __name__=='__main__':
    calibrate()
