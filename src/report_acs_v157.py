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
             queue=paired(q,['ade','speed','long1']))
    atomic(WEB/'scorecard.json',out)
    print('final report',history,good)


if __name__=='__main__':
    run()
