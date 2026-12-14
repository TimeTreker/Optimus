"""Paired location and optional local-crop sensitivity. The latter is a shadow evaluation only."""
import json,gzip,time
from collections import Counter
import numpy as np
import torch
import build_memory5k as b
import eval_sd5k as v
from align5k import *
from sd5k import VARIANTS
from sd_local_map import LocalMap,road_features,RoadGuard,metric
from location_service import translated,navigation_fix

def load_model(path):
    model=AlignmentNet().eval()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
    return model
from sd_temporal_bev import fixed,decode

SHOW=('clean','m3','m5','reverse','lateral','stale','broken')
def init():
    global net
    src.init();v.init()
    net=load_model(OUT/'align.pt')

@torch.inference_mode()
def clip(c):
    poses=src.poses(c)
    with np.load(OUT/f'cost-{c:02d}.npz') as f:
        z=torch.from_numpy(f['test']).flatten(0,1)
    logits=torch.cat([net(chunk) for chunk in z.split(128)]).numpy().reshape(100,len(SCENES),13,13)
    streams={k:RegisteredMemory(b.meta['cuts'],net) for k in SCENES}
    unaligned={k:RoadGuard() for k in SCENES}
    stats={k:[v.total(),v.total()] for k in SCENES}
    records=[];errors=[]
    r=np.load(SD/f'roads-{c:02d}.npy')
    with np.load(WORK/f'train-{c:02d}.npz') as f:starts=f['starts']
    for i,direct,graph,prior,corrected,entries,n,x,p in b.causal_frames(c):
        j=i%100
        pose=poses[j];tx=torch.from_numpy(x);base=fixed(v.base,tx)
        out={};trace={};err=[];cases={}
        for idx,mode in enumerate(SCENES):
            roads,offset=request(pose,mode,c)
            layer=streams[mode].guarded(prior,b.steps[i],roads,src.evidence[i],graph,logits[j,idx])
            est=streams[mode].estimate
            # Compute navigation fix from the biased input. Only this scorer knows the injected error.
            raw=translated(*pose[:2],offset@rotation(pose[2]).T)
            fix=navigation_fix((*raw,pose[2]),est,i,j*.1,str(c))['navigation_fix']
            d=metric(fix['latitude'],fix['longitude'])-metric(*pose[:2])
            remaining=np.linalg.norm(d)
            assert abs(remaining-np.linalg.norm(est.shift-offset))<1.e-5
            err.append([float(np.linalg.norm(offset)),float(remaining),est.confidence,est.spread,
                     float(est.decision=='off'),float(est.decision=='move')])
            original=transform(roads,[0.,0.])
            if mode in ('clean','m1','m3','m5'):
                amount=0 if mode=='clean' else int(mode[1])
                original=src.nav.local(*pose,(amount*.6,amount*.8))
            if mode in ('stale','broken'):
                # Baseline perturbs the graph AFTER the viewport clip, including outlying fake spurs.
                original=src.corrupt(src.nav.local(*pose),mode,c)
            before=unaligned[mode].read(prior,original,src.evidence[i],graph)
            f1=road_features(before,x)
            if mode in OLD:
                check=r[starts[j]:starts[j+1],VARIANTS.index(OLD[mode])]
                # Paired control uses the exact archived descriptors, including boundary rounding.
                assert np.array_equal(f1,check),(mode,i,np.max(np.abs(f1-check)))
                f1=check
            f2=road_features(layer,x)
            for suffix,features in zip(('0','1'),(f1,f2)):
                out[mode+suffix]=decode(entries,p,v.head(tx,base,torch.from_numpy(features)),b.meta['order'])
            if mode in SHOW:
                def encode_map(m):
                    return [[np.rint(np.array(g['points'])*100).astype(int).tolist(),g['state']] for g in m.roads]
                trace[mode]=dict(pre=encode_map(before),post=encode_map(layer),estimate=est.serialize(),
                         raw_error=float(np.linalg.norm(offset)),error=float(remaining),bias=offset.tolist())
        # Reference labels are only opened after emitting the predictions.
        targets,_=b.data.references(i)
        for mode in SCENES:
            for q in range(2):stats[mode][q].update([out[mode+str(q)]],[targets])
        records.append(dict(data=trace,pred={k:t for k,t in out.items() if k[:-1] in SHOW}))
        errors.append(err)
    with gzip.open(OUT/f'pred-{c:02d}.gz','wt',compresslevel=1) as f:
        json.dump(records,f,allow_nan=False,separators=(',',':'))
    return c,stats,errors

def evaluate():
    torch.set_num_threads(1)
    t=time.monotonic()
    training=read(OUT/'training.json');ref=read(SD/'report.json')
    assert training['sha']==digest(OUT/'align.pt')
    assert ref['manifest']==digest(ROOT/'samples.json') and digest(SD/'roads.pt')==read(OUT/'ready.json')['roads']
    stats={k:[v.total(),v.total()] for k in SCENES}
    errors=np.empty((50,100,len(SCENES),6))
    with mp.get_context('fork').Pool(10,initializer=init) as pool:
        for n,(c,part,err) in enumerate(pool.imap_unordered(clip,range(50))):
            errors[c]=err
            for k in SCENES:
                for q in range(2):v.accumulate(stats[k][q],part[k][q])
            if n%10==9:print(n+1,round(time.monotonic()-t,1),flush=True)
    metrics={}
    for j,m in enumerate(SCENES):
        raw,post,trust,sigma,off,move=errors[:,:,j,:].reshape(-1,6).T
        v0,v1=[q.report() for q in stats[m]]
        if m in OLD:assert abs(v0['macro_f1']-ref['metrics'][OLD[m]]['vectors']['macro_f1'])<1e-7
        score=dict(raw=float(raw.mean()),mean=float(post.mean()),median=float(np.median(post)),
               p95=float(np.percentile(post,95)),first=float(post[::100].mean()),steady=float(post.reshape(50,100)[:,10:].mean()),
               improvement=float((post<raw-.01).mean()),regression=float((post>raw+.01).mean()),
               worse1m=float((post>raw+1.).mean()),within1m=float((post<1.).mean()),trust=float(trust.mean()),
               off=float(off.mean()),moved=float(move.mean()),before=v0['macro_f1'],after=v1['macro_f1'])
        print(m,{k:round(t,4) for k,t in score.items() if k in ('mean','median','p95','regression','before','after')},flush=True)
        metrics[m]=dict(score=score,original=v0,registered=v1)
    np.save(OUT/'errors.npy',errors)
    atomic_json(OUT/'report.json',dict(metrics=metrics,training=training,manifest=ref['manifest'],
            history=ref['metrics']['on']['vectors']['macro_f1'],checkpoint=training['sha']))
