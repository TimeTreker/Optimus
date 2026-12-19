"""Freeze the V6 guard as a second input, without any reference geometry in model features."""
from copy import deepcopy
import multiprocessing as mp
from pathlib import Path
import sys
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

import report_metis_v6 as v6
from decode_metis_v6 import Output
from metis_v2 import relative
from train_metis_head_b import OUT,SIX,read,atomic_json,digest,groups,source

MAP=OUT/'graph'


def load():
    global live,mask
    torch.set_num_threads(1)
    v6.OUT=SIX
    ckpt=v6.load()
    info=read(SIX/'guard'/'policy.json')
    assert info['policy']==digest(SIX/'balanced.json')
    plan=read(SIX/'balanced.json')
    assert plan['checkpoint']==ckpt
    live=info['chosen']['config']
    mask=plan['mask']['chosen']['config']


def frames(name,entry):
    if name=='old':
        with np.load(v6.FIVE/'old'/f"{entry['index']}.npz") as archive:
            def stream(cut):
                for j in range(cut,cut+36 if cut else 100):
                    yield j,tuple(archive[f'{cut}-{j}-{k}'] for k in range(5))
            yield from emit(name,entry,stream)
        return
    def stream(cut):
        for i,_,obs in v6.five.stream(entry,name in ('fresh','expert'),bool(cut),name=='expert'):
            yield int(i)-entry['begin'],obs
    yield from emit(name,entry,stream)


def emit(name,entry,stream):
    bank,main=[],v6.five.Evaluation()
    trials={}
    poses=[]
    training=name in ('scale','expert')
    cuts=(30,60) if name=='old' else () if training or name=='dev' else (30,)
    for j,obs in stream(0):
        assert j==len(poses)
        pose=obs[-1]
        poses.append(pose)
        v6.bank_update(bank,main,obs)
        result=v6.options(bank,pose,[live])[0]
        yield -1,j,j,result,poses
        if j+1 in cuts:
            trials[j+1]=bank.copy(),v6.five.Evaluation(deepcopy(main.history))
        if training:
            if j%8!=entry['index']%8:
                continue
            step=(3,6,10,15,20,10)[(j//8+entry['index'])%6]
        elif name!='old' and j%10==9 and j!=29:
            step=10
        else:
            continue
        dest=entry['begin']+j+step
        if dest>=entry['end']:
            continue
        array=(v6.five.expert_train_poses if name=='expert' else
               v6.frozen.other_poses if name=='fresh' else v6.frozen.poses)
        future_pose=array[dest]
        age=future_pose[0]-pose[0]
        if .001<age<=2.1001 and (training or abs(age-1.)<.01):
            # After the anchor only odometry advances. No masked frame is ever observed.
            result=v6.options(bank,future_pose,[mask])[0]
            yield 0,j+step,j,result,poses
    for cut,(saved,branch) in trials.items():
        for j,obs in stream(cut):
            assert cut<=j<cut+36
            hidden=branch.hidden(obs,j-cut)[0]
            if j-cut<20:
                result=v6.options(saved,poses[j],[mask])[0]
                yield cut,j,cut-1,result,poses
            else:
                q,g=hidden['full']
                result=Output(q,g,np.arange(len(q)),np.zeros_like(g),q,np.zeros(len(q)))
                yield cut,j,j,result,poses


def supervise(q,i,archive):
    # Supervision is stored separately and only for training clips.
    count,geom,links=archive
    n=int(count[i])
    ref=geom[i,:n,0].astype('f4')
    known,edge=links[i,:,:n,:n].astype(bool)
    incident=(edge&known).any(0)|(edge&known).any(1)
    dist=np.linalg.norm(q[:,None]-ref[None],axis=-1).mean(-1)
    a,b=linear_sum_assignment(dist)
    result=np.zeros((len(q),26),'f4')
    result[:,24]=10.
    result[a,:24]=(ref[b]-q[a]).reshape(len(a),24)
    result[a,24]=dist[a,b]
    result[a,25]=incident[b]
    return result


def cache(job):
    name,r=job
    key=name+'-'+str(r['index'])
    train=name in ('scale','expert')
    views=[]
    for cut,at,anchor,out,poses in frames(name,r):
        views.append((cut,at,anchor,out))
    q,edge,ages,origin,counts,offsets,delta=[],[],[],[],[],[0],[]
    for cut,at,anchor,out in views:
        q.append(out.q)
        i,j=np.where(out.links)
        edge.append(np.column_stack([i+offsets[-1],j+offsets[-1],out.memory[i,j]]))
        ages.append(out.age)
        origin.append(out.origin)
        counts.append((cut,at,anchor))
        offsets.append(offsets[-1]+len(out.q))
        dt=poses[at][0]-poses[anchor][0]
        delta.append([*relative(poses[anchor],poses[at]),dt])
    path=target/(key+'.npz')
    a=dict(q=np.concatenate(q),edge=np.concatenate(edge).astype('i4'),ages=np.concatenate(ages).astype('f4'),
           origin=np.concatenate(origin),counts=np.array(counts,'i4'),offsets=np.array(offsets,'i4'),
           delta=np.array(delta,'f4'))
    assert np.isfinite(a['q']).all() and len(poses)==r['end']-r['begin']
    np.savez(path,**a)
    if train:
        y=[supervise(out.q,at+r['begin'],labels[name]) for cut,at,anchor,out in views]
        np.save(target/(key+'-targets.npy'),np.concatenate(y))
    return key,len(poses),len(views)-len(poses),len(a['q'])


def build(smoke):
    global target,labels
    load()
    target=OUT/'graph-pilot' if smoke else MAP
    target.mkdir(exist_ok=True)
    if not smoke:
        assert read(OUT/'graph-pilot'/'info.json')['upstream']==digest(SIX/'guard'/'policy.json')
    parts=groups()
    expert={r["index"]:r["split"] for r in read(v6.frozen.V3/"extra.json")["routes"]}
    for r in parts["expert"]:
        r["split"]=expert[r["index"]]
        assert r["split"]==1
    parts['old']=[dict(index=j,begin=0,end=100) for j in range(50)]
    jobs=[(name,r) for name in ('scale','expert','dev','held','fresh','old')
          for r in (parts[name][:2] if smoke else parts[name])]
    labels={name:tuple(source(name)(k) for k in ('lane_count','lane_geometry','lane_links')) for name in ('scale','expert')}
    start=time.monotonic()
    manifest={}
    with mp.get_context('fork').Pool(8 if smoke else 14) as pool:
        for j,(k,n,h,m) in enumerate(pool.imap(cache,jobs)):
            manifest[k]=(n,h,m)
            if smoke or j%150==0:
                print(j,k,n,h,m,round(time.monotonic()-start,1))
    result=dict(upstream=digest(SIX/'guard'/'policy.json'),audit=digest(OUT/'audit.json'),items=manifest)
    atomic_json(target/'info.json',result)
    print('V6 map records',len(manifest))


if __name__=='__main__':
    with torch.inference_mode():
        build(sys.argv[1]=='map-pilot')
