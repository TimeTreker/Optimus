"""Validate time profiles on dev-only continuous twenty-frame blackouts."""
from collections import Counter
import multiprocessing as mp
import numpy as np
import torch
import cache_metis_head_map as cache
from train_metis_v7 import ROOT,WEB,groups,read,digest,atomic_json,status
from metis_head_fusion import read_map,frames
from decode_metis_v7 import predict,estimates,restore,correct
from metis_v2 import relative
from score_metis_v2 import measure,report


def gain(name,time):
    if name=='off': return 0.
    if name=='full': return 1.
    if name=='ramp': return min(time,1.)
    if name=='delayed': return min(max(2.*time-1.,0.),1.)
    if name=='decay': return max(0.,min(time,2.-time))
    raise KeyError(name)


def segment(entry):
    assert entry['split']==2
    source=cache.v6
    live=source.five.Evaluation()
    data=read_map('dev',entry['index'])
    static=list(frames(data,(data['q'],)*3))
    intact=[z for cut,j,z,_ in static if cut<0]
    bank=[]
    for i,_,obs in source.five.stream(entry):
        source.bank_update(bank,live,obs)
        if i==entry['begin']+29:break
    pose=source.frozen.poses[entry['begin']:entry['begin']+50]
    assert len(pose)==50 and np.allclose(pose[29],bank[-1].pose)
    samples=[(-1,j,j,item) for j,item in enumerate(intact[:30])]
    for j in range(30,50):
        out=source.options(bank,pose[j],[cache.mask])[0]
        samples.append((30,j,29,out))
    edges,off,delta=[],[0],[]
    for cut,t,a,out in samples:
        u,v=np.where(out.links)
        edges.append(np.column_stack([u+off[-1],v+off[-1],out.memory[u,v]]))
        off.append(off[-1]+len(out.q))
        delta.append([*relative(pose[a],pose[t]),pose[t,0]-pose[a,0]])
    data=dict(counts=np.array([row[:3] for row in samples]),offsets=np.array(off),
              edge=np.concatenate(edges),delta=np.array(delta,'f4'))
    for k,field in [('q','q'),('origin','origin'),('ages','age')]:
        data[k]=np.concatenate([getattr(row[-1],field) for row in samples]).astype('f4')
    hypotheses=list(estimates(data,predict(data,pose,nets)))
    stats={k:Counter() for k in profiles}
    for j in range(30,50):
        views={k:correct(samples[j][-1],hypotheses[j],(gain(k,pose[j,0]-pose[29,0]),.38,0))
               for k in profiles}
        target=source.frozen.reference(entry['begin']+j)[0]
        for k,v in views.items():
            stats[k].update(measure(v.q,v.links,np.arange(len(v.q)),*target)[0])
    return stats


def run():
    global profiles,nets
    profiles=['off','full','ramp','delayed','decay']
    cache.load()
    nets=restore(read(ROOT/'trained.json')['epochs'])
    status('开发集 · 固定锚点遮挡 20 帧，核对历史修正时机')
    stats={k:Counter() for k in profiles}
    with mp.get_context('fork').Pool(10) as pool:
        for row in pool.imap(segment,groups()['dev']):
            for k,v in row.items():stats[k].update(v)
    result={k:report(v) for k,v in stats.items()}
    assert all(t['frames']==860 for t in result.values())
    # Protect both distance thresholds. Among the eligible curves, prefer correct connections.
    base=result['off']
    options=[k for k,v in result.items() if v['half']>=base['half'] and v['tp']>=base['tp']
             and v['edge_precision']>=.98 and v['true_edges']>=base['true_edges']]
    best=max(options,key=lambda k:(result[k]['true_edges'],result[k]['half'],result[k]['tp'])) if options else 'off'
    outcome=dict(results=result,profile=best,parent=digest(ROOT/'calibrated.json'))
    print({k:[v['tp'],v['half'],v['true_edges'],v['fp_known']] for k,v in result.items()},best)
    atomic_json(ROOT/'profile.json',outcome)
    atomic_json(WEB/'profile.json',outcome)


if __name__=='__main__':
    with torch.inference_mode():
        run()
