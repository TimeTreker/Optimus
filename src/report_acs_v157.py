"""Pair by recording, not adjacent frames. The dev and hold results never select a candidate."""
from collections import Counter
from pathlib import Path
import hashlib
import numpy as np
from data_acs_v157 import OUT,WEB,read
from route_acs_v153 import atomic
from milestone_acs_v157 import criteria,entry


def paired(routes,keys):
    rng=np.random.default_rng(157)
    comparison={}
    for key in keys:
        comparison[key]={}
        for b in ['v155','v156','cv']:
            d=np.array([r['v157'][key]-r[b][key] for r in routes
                        if r['v157'][key] is not None and r[b][key] is not None])
            if not len(d):continue
            index=rng.integers(len(d),size=(10000,len(d)))
            lo,hi=np.quantile(d[index].mean(axis=1),[.025,.975])
            comparison[key][b]=dict(fewer=int((d<0).sum()),more=int((d>0).sum()),
                   equal=int((d==0).sum()),delta=float(d.mean()),interval=[float(lo),float(hi)])
    return comparison



def episodes(pack):
    """Contiguous decision opportunities on one acquisition (no gaps after audit)."""
    actual=pack['y'][:,1,0]
    v=pack['speed']
    good=(v<.45)&pack['valid'][:,1]
    launch=good&(actual>=.5)
    seq=np.arange(len(v))+1
    wait=seq-np.maximum.accumulate(np.where(v<.05,0,seq))
    masks={'stop':good&(abs(actual)<.1),'launch':launch,
           'after_wait':launch&(wait>=10),'moving_launch':launch&(v>=.05)}
    out={}
    for condition,mask in masks.items():
        ids=np.flatnonzero(mask)
        if not len(ids):continue
        groups=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
        result={}
        for model in ('v155','v156','v157'):
            x=pack[model]
            blocked=(x[:,1,0]<.35)|~(x[...,0]>.65).any(1)
            fail=~blocked if condition=='stop' else blocked
            result[model]=dict(frames=len(ids),errors=int(fail[ids].sum()),runs=len(groups),
                any_error=sum(int(fail[g].any()) for g in groups),
                failed=sum(int(fail[g].all()) for g in groups))
        out[condition]=result
    return out


def opportunities(ev):
    """Describe the held observations after selection. Never feed these back to the model."""
    total={}
    clips={}
    for key in ev['routes']:
        if not key.startswith('traffic-'):continue
        with np.load(OUT/'offline'/(key+'.npz')) as p:
            rows=episodes(dict(p))
        clips[key]=rows
        for condition,models in rows.items():
            acc=total.setdefault(condition,{})
            for name,m in models.items():
                acc.setdefault(name,Counter()).update(m)
    assert len(clips)==12
    for name in ('v155','v156','v157'):
        for condition,count,error in [('launch','launch','miss'),('stop','stop','creep')]:
            m=total[condition][name]
            scored=ev['groups']['traffic'][name]
            assert (m['frames'],m['errors'])==(scored[count],scored[error])
        assert total['after_wait'][name]['frames']==read(WEB/'audit.json')['held']['after_wait']
    return dict(total=total,clips=clips)


def horizons(ev):
    """Compare matched readouts at each horizon using only the frozen outputs."""
    digest=ev['weights']['v157']
    result={}
    for group in ('dev','queue'):
        rows=[]
        for name in ev['routes']:
            if group=='dev' and name.startswith('dev-'):
                with np.load(Path('/out56/offline')/(name+'.npz')) as old, np.load(
                        OUT/'offline'/(name+'-'+digest+'.npz')) as new:
                    for k in ('frames','y','valid'):np.testing.assert_array_equal(old[k],new[k])
                    rows.append(dict(y=new['y'],valid=new['valid'],v157=new['prediction'],
                                     v155=old['v155'],v156=old['v156']))
            elif group=='queue' and name.startswith('traffic-') and name.endswith('-queue'):
                with np.load(OUT/'offline'/(name+'.npz')) as z:rows.append(dict(z))
        assert len(rows)==(43 if group=='dev' else 6)
        p={k:np.concatenate([m[k] for m in rows]) for k in ('valid','y','v155','v156','v157')}
        valid=p['valid']
        n=valid.sum(axis=0)
        assert (n>0).all()
        result[group]={'n':n.tolist()}
        for key in ('v155','v156','v157'):
            xy=p[key].astype(np.float64)-p['y']
            vx=np.diff(xy[...,0],axis=1,prepend=0.)*2
            np.testing.assert_allclose(abs(vx[valid]).mean(),ev['groups'][group][key]['speed'],atol=1.e-6)
            def mean(a):
                return ((a*valid).sum(axis=0)/n).round(6).tolist()
            result[group][key]=dict(speed=mean(abs(vx)),bias=mean(vx),
                                    forward=mean(abs(xy[...,0])),lateral=mean(abs(xy[...,1])))
    return result


def run():
    ev=read(WEB/'eval.json')
    gate=read(WEB/'milestone.json')
    assert ev['complete'] and gate['weight']==ev['weights']['v157']
    assert gate['weight']==hashlib.sha256((OUT/'model.pt').read_bytes()).hexdigest()
    dev=[m for k,m in ev['routes'].items() if k.startswith('dev-')]
    q=[m for k,m in ev['routes'].items() if k.startswith('traffic-') and k.endswith('-queue')]
    assert len(dev)==43 and len(q)>=4 and ev['frames']==9598
    score=dict(ev['groups'],regular=ev['groups']['dev'])
    base=[entry(score,k,k) for k in ('v155','v156')]
    candidate=entry(score,'v157','v157')
    _,good=criteria(candidate,base)
    seen=set()
    history=[]
    for n in range(1,gate['round']+1):
        r=read(WEB/('round-%02d.json'%n))
        steps=r['steps']
        seen.update((a['clip'],a['start']+i) for a in steps for i in range(6))
        history.append(dict(epoch=n,mean=r['mean'],n=6*len(steps),unique=len(seen),
            seconds=steps[-1]['elapsed'],clips=len({x[0] for x in seen}),devices=dict(Counter(s['device'] for s in steps))))
    out=dict(train=history,selected=gate['best'],held_passed=good,candidate=candidate,base=base,
             comparisons=paired(dev,['ade','speed','lateral','heading','curvature','p95']),
             horizons=horizons(ev),episodes=opportunities(ev),queue=paired(q,['ade','speed','long1']))
    atomic(WEB/'scorecard.json',out)
    print('final report',history,good)


if __name__=='__main__':
    run()
