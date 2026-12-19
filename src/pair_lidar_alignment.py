"""Evaluate both registration methods on the exact same frame-camera strata."""
from pathlib import Path
import gzip
import json
import numpy as np

from score_lidar_alignment import VIEW,BIAS
from town15_fit_cache import atomic_json


def rows(group,tag,sha):
    with gzip.open(VIEW/group/(tag+'.json.gz'),'rt') as f:
        d=json.load(f)
    assert d['sha']==sha and d['tag']==tag
    return d['rows']


def pair():
    raw=json.loads((VIEW/'alignment.json').read_bytes())
    bank=json.loads((VIEW/'submap.json').read_bytes())
    assert raw['frames']==bank['frames']==9598
    totals={k:sum(e['stats'][k] for e in bank['clips']) for k in bank['clips'][0]['stats']}
    points=[]
    ids=[]
    age=[]
    for item in sorted(bank['clips'],key=lambda e:e['tag']):
        name=item['tag']
        original,memory=[rows(folder,name,item['sha']) for folder in ('alignment','submap')]
        for i,(a,b) in enumerate(zip(original,memory,strict=True)):
            assert a['frame']==b['frame'] and b['stats']['past']<=min(i,10)
            assert b['stats']['added']==len(b['extra'])
            age.append(b['stats']['past'])
            for v in range(4):
                for s in (0,1,2):
                    single=a['readings'][s][v]
                    multi=b['readings'][s][v]
                    bias=BIAS[s,v]
                    assert multi['n']>=single['n']
                    ids.append([name,i,v,a['frame'],s])
                    points.append([single['n'],multi['n'],abs(single['delta']+bias),
                                   abs(multi['delta']+bias),s])
    data=np.asarray(points)
    assert len(data)==38392*3
    def group(lo,hi):
        mask=(data[:,0]>=lo)&(data[:,0]<hi)
        noisy=data[mask&(data[:,4]>0)]
        clean=data[mask&(data[:,4]==0)]
        return dict(start=lo,stop=hi,n=len(noisy),clean_n=len(clean),
            available=int((noisy[:,1]>noisy[:,0]).sum()),
            increased=int(((noisy[:,0]<3)&(noisy[:,1]>=3)).sum()),
            single=float(noisy[:,0].mean()),multi=float(noisy[:,1].mean()),
            coarse=float(noisy[:,2].mean()),corrected=float(noisy[:,3].mean()),
            false_single=float(clean[:,2].mean()),false_multi=float(clean[:,3].mean()),
            better=int((noisy[:,3]<noisy[:,2]).sum()),worse=int((noisy[:,3]>noisy[:,2]).sum()))
    bins=[0,3,10,30,60,1000000]
    cases={}
    for key,mask in {
        'rescued':(data[:,0]<3)&(data[:,3]<data[:,2])&(data[:,4]>0),
        'missed':(data[:,0]<3)&(data[:,1]<3)&(data[:,4]>0),
        'more':(data[:,1]>data[:,0])&(data[:,3]<data[:,2])&(data[:,4]>0),
        'less':(data[:,3]>data[:,2])&(data[:,4]>0),
        'false_positive':(data[:,3]>data[:,2])&(data[:,4]==0)}.items():
        use=np.flatnonzero(mask)
        cases[key]=[ids[i] for i in use[::max(1,len(use)//12)][:12]]
    result=dict(totals=totals,frames=len(age),groups=[group(i,j) for i,j in zip(bins,bins[1:])],
                all=group(0,bins[-1]),cases=cases)
    print(result['totals'],result['all'],flush=True)
    atomic_json(VIEW/'paired-density.json',result)


if __name__=='__main__':
    pair()
