"""Verify raw joint updates and paired samples, without running the simulator."""
import json
from pathlib import Path
import torch
import numpy as np
from route_acs_v153 import OUT,atomic


def audit():
    before,after=(torch.load(OUT/path,map_location='cpu',weights_only=True)
                  for path in ('warm.pt','model.pt'))
    assert before['stats']['stage']=='warm' and after['stats']['stage']=='joint'
    assert before['arch']==after['arch']=='ACS-BEV-V1.53-road'
    assert before['model'].keys()==after['model'].keys()
    changes={}
    for name,p in after['model'].items():
        w=before['model'][name]
        assert torch.isfinite(p).all()
        if not torch.equal(p,w):
            key=name.split('.')[0]
            changes[key]=changes.get(key,0)+int(torch.count_nonzero(w!=p))
    assert all(changes.get(k,0)>0 for k in ('visual','lidar','writer','spatial','shared','planner'))
    result={'changed':changes,'stats':after['stats']}
    base=OUT/'cuda'
    if not (base/'dev.npz').exists():
        base=OUT
    with np.load(base/'dev.npz') as d,np.load(base/'v12dev.npz') as ref:
        for k in ('tag','category','index','y','valid','ego','v12','device'):
            np.testing.assert_array_equal(d[k],ref[k])
        assert d['valid'].all() and d['y'].shape==(86,3,6,2)
        assert len(np.unique(d['tag']))==43
        assert np.array_equal(d['tag'][::2],d['tag'][1::2])
        rows=[]
        for key in ('v12','v153'):
            err=np.linalg.norm(d[key]-d['y'],axis=-1).reshape(43,2,3,6)
            assert np.isfinite(err).all()
            rows.append(err.mean((1,2,3)))
        result['ade_improved']=int((rows[1]<rows[0]).sum())
        result['paths']=[dict(tag=str(tag),v12=float(a),v153=float(b))
                         for tag,a,b in zip(d['tag'][::2],*rows)]
        # Keep the three timestamps separate. Pooling them can conceal a
        # particularly difficult first sample taken before any acceleration.
        result['starts']=[]
        for j in range(3):
            ix=d['category']=='start'
            info=dict(speed=float(d['ego'][ix,j,0].mean()*12))
            for field in ('v12','v153','y'):
                x=d[field][ix,j,1,0]
                info[field]=dict(mean=float(x.mean()),below_tracker_min=int((x<.35).sum()))
            result['starts'].append(info)
    train,raw=[],[]
    fit=json.loads((OUT/'routes.json').read_text())['train']
    ids={(r['clip'],r['start']) for r in json.loads((OUT/'web'/'joint.json').read_text())['steps']}
    for e in fit:
        with np.load('/job/ego/'+e['sha']+'.npz') as z:
            speed,valid,y=z['car'][:,0],z['valid'][:,1],z['waypoints'][:,1,0]
            for i in np.where(valid & (np.abs(speed)<.05))[0]:
                train.append(float(y[i]))
                if any((e['tag'],k) in ids for k in range(i-2,i+1)):
                    raw.append(float(y[i]))
    def support(rows):
        return dict(frames=len(rows),below_tracker_min=int((np.asarray(rows)<.35).sum()))
    result['at_rest']=dict(pool=support(train),joint=support(raw))
    atomic(OUT/'web'/'audit.json',result)
    print(changes,result['ade_improved'])


if __name__=='__main__':
    audit()
