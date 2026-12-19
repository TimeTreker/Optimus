"""Offline scale audit. Reads past motion only, no policy or future labels."""
from pathlib import Path
import numpy as np
from prepare_metis_native import PARENT, V3, WEB, groups, atomic_json


def summarize(table,entries):
    speeds=[]
    for e in entries:
        t=table[e['begin']:e['end']]
        dt=np.diff(t[:,0])
        valid=(dt>.05)&(dt<.18)
        speeds.append(np.linalg.norm(np.diff(t[:,4:6],axis=0),axis=1)[valid]/dt[valid])
    speed=np.concatenate(speeds)
    assert np.isfinite(speed).all()
    return dict(transitions=len(speed),quantiles=np.percentile(speed,[50,90,95,99,100]).tolist(),
                above5=int((speed>5.).sum()),above7=int((speed>=7.).sum()),above12=int((speed>=12.).sum()))


def border_stats():
    """Post-hoc on V7-H only. Distance of the join to the nearest raster boundary."""
    from collections import Counter
    import torch
    from scipy.optimize import linear_sum_assignment
    from score_metis_head_b import inputs
    from metis_head_fusion import read_map,frames
    from decode_metis_v7 import restore,predict,estimates,correct
    from train_metis_v7 import ROOT as SEVEN
    from prepare_metis_native import OUT,read
    from profile_metis_v7 import gain

    torch.set_num_threads(1)
    policy=read(SEVEN/'calibrated.json')['observed']
    profile=read(SEVEN/'profile.json')['profile']
    net=restore(read(SEVEN/'trained.json')['epochs'])
    archive=inputs('held')
    ref=read(SEVEN/'viewer'/'metrics.json')['held']['groups']
    result={k:Counter() for k in ('auto','timed')}
    for e in groups()['held']:
        idx=e['index']
        with np.load(OUT/'predictions'/f'path-{idx}.npz') as rec:
            ids,pose=rec['ids'],rec['pose']
        data=read_map('held',idx)
        preds=estimates(data,predict(data,pose,net))
        for (cut,j,view,_),pred,meta in zip(frames(data,(data['q'],)*3),preds,data['counts'],strict=True):
            if cut>0:
                continue
            weight=gain(profile,pose[j,0]-pose[meta[2],0])
            v=correct(view,pred,(weight,.38,0) if not cut else policy)
            counts=result['auto' if cut else 'timed']
            i=ids[j]
            n=int(archive[0][i])
            y=archive[1][i,:n,0].astype('f4')
            known,link=archive[2][i,:,:n,:n].astype(bool)
            u,w=np.where(known&link)
            if not len(u):
                continue
            costs=np.linalg.norm(v.q.astype('f4')[:,None]-y[None],axis=-1).mean(-1)
            a,b=linear_sum_assignment(costs)
            valid=costs[a,b]<=1.
            detected=np.zeros((n,n),bool)
            detected[np.ix_(b[valid],b[valid])]=v.links[np.ix_(a[valid],a[valid])]
            hit=detected[u,w]
            join=np.stack([y[u,-1],y[w,0]],axis=1)
            x,side=join[:,:,0],join[:,:,1]
            margin=np.stack([28.-x,8.+x,16.-np.abs(side)],-1).min(1)
            region=np.where(margin.min(1)<=2.,margin.argmin(1),3)
            for k,name in enumerate(('front','rear','lateral','inner')):
                counts[name]+=int((region==k).sum())
                counts[name+'_hits']+=int(hit[region==k].sum())
    for k,c in result.items():
        assert sum(v for name,v in c.items() if name.endswith('_hits'))==ref[k]['v7h']['true_edges']
        assert sum(v for name,v in c.items() if not name.endswith('_hits'))==ref[k]['v7h']['target_edges']
    return result


if __name__=='__main__':
    parts=groups()
    base=np.load(PARENT/'poses.npy',mmap_mode='r')
    expert=np.load(V3/'expert-poses.npy',mmap_mode='r')
    stats={k:summarize(expert if k=='expert' else base,parts[k]) for k in ('scale','expert','dev','held')}
    stats['connections']=border_stats()
    atomic_json(WEB/'field-of-view.json',stats)
    print(stats)
