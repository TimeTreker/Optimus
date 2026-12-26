"""Offline audit and paired route-level summary. Never used for checkpoint selection."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,sys
import numpy as np
import torch
from evaluate_acs_v113 import (WEB,ROOT,COUNTS,SOURCES,read,save,counts,aggregate,
                              decode,checkpoint,Stream,attach_packet,amp,splits)


def metrics(c):
    def ratio(x,y):
        return c[x]/c[y] if c.get(y) else None
    return dict(coverage=ratio('road_tp','road_gt'),road=ratio('road_tp','road_union'),
                edge=ratio('edge_hit','edge_gt'),precision=ratio('edge_valid','edge_pred'),
                gap=ratio('long','samples'),recall=ratio('hit','occ'),
                occ=c['hit']/(c['occ']+c['fp']) if c['occ']+c['fp'] else None,
                free=ratio('f_hit','f_union'),bad=ratio('in_bad','inside'),fp=c['in_fp']/c['n'],
                height=ratio('h_sum','h_n'),high=ratio('high_sum','high_n'))


def route_deltas(rows):
    # Pair on the route, not the frame. All traversals of the same path share
    # one estimator. The percentile interval is descriptive on this small set.
    groups=aggregate(rows)
    rng=np.random.default_rng(113)
    out={}
    for split in COUNTS:
        paths=sorted({r['path'] for r in rows if r['split']==split})
        if not paths:continue
        cohort={}
        for ref in SOURCES:
            values=defaultdict(list)
            for path in paths:
                p=groups['path-'+str(path)]
                a,b=metrics(p[ref]),metrics(p['trial'])
                for k,x in a.items():
                    if x is not None and b[k] is not None:
                        values[k].append(b[k]-x)
            stats={}
            for k,v in values.items():
                favorable=-1 if k in ('gap','bad','fp') else 1
                bound=None
                if len(v)>=5:
                    boot=rng.choice(v,size=(5000,len(v)),replace=True).mean(1)
                    bound=np.quantile(boot,[.025,.975]).tolist()
                stats[k]=dict(delta=float(np.mean(v)),n=len(v),interval=bound,
                              improved=int((np.asarray(v)*favorable>0).sum()),
                              worse=int((np.asarray(v)*favorable<0).sum()))
            cohort[ref]=stats
        out[split]=cohort
    return out


def inspect(folder,complete):
    rows=read(folder/'index.json')
    assert len({(r['tag'],r['index']) for r in rows})==len(rows)
    for i,r in enumerate(rows):
        path=folder/r['tag']/f"{r['index']}.json"
        d=read(path)
        assert all(d[k]==r[k] for k in ('frame','tag','index','valid','fresh','scores'))
        assert set(d['scores'])==set(d['masks'])==set(SOURCES+['trial'])
        y=decode(d['fixed'])
        assert r['valid']==bool((y&32).any())
        trial=decode(d['masks']['trial'])
        assert not ((trial&224)!=0).any()
        assert decode(d['height']).shape==y.shape
        cf=decode(d['conflict'])>0
        assert ((trial[cf]&3)==2).all()
        if i%10==0:
            for name,mask in d['masks'].items():
                a=counts(y,decode(mask),d['cells'],pure=name=='pure')
                assert all(r['scores'][name].get(k)==v for k,v in a.items())
        if r['split'] in ('repeated','new'):
            assert all((WEB/'cameras'/r['tag']/f"{r['frame']}-{k}.jpg").is_file()
                       for k in ('front','rear','left','right'))
    if complete:
        totals=aggregate(rows)
        assert totals==read(folder/'metrics.json')
        for split in set(r['split'] for r in rows):
            assert sum(r['split']==split for r in rows)==COUNTS[split]
        with (folder/'frames.csv').open('w') as f:
            fields=['tag','path','split','index','frame','fresh','model',*metrics(totals['quick']['trial'])]
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            for r in rows:
                if not r['valid']:continue
                for name,c in r['scores'].items():
                    writer.writerow(dict({k:r[k] for k in fields[:6]},model=name,**metrics(c)))
        save(folder/'paired.json',route_deltas(rows))
    print('VERIFIED',folder,len(rows),flush=True)


@torch.no_grad()
def causal():
    torch.set_num_threads(10)
    model,n=checkpoint(ROOT/'latest.pt')
    m=read(ROOT/'manifest.json')
    e=next(e for e in m['train'] if e['tag']=='scale-608')
    raw,*_=Stream(e,0,hold=-1,drop=False).window(60,63,False)
    attach_packet(e,raw)
    steps,cams,scans,depth=raw
    assert any(i>60 for i,m in cams) and any(i>60 for i in scans)
    altered=(steps,{k:255-v if k[0]>60 else v for k,v in cams.items()},
             {i:(torch.zeros_like(x),cell) if i>60 else (x,cell) for i,(x,cell) in scans.items()},
             {i:torch.full_like(x,256.) if i>60 else x for i,x in depth.items()})
    with amp('cpu'):
        first=model(raw)
        second=model(altered)
    values={}
    for k in ('road','edge','occ','free','height','divider'):
        v=(first[k]-second[k]).abs()
        assert float(v[0].max())==0 and float(v[1:].max())>0
        values[k]=[float(v[0].max()),float(v[1:].max())]
    save(WEB/'causal.json',dict(checkpoint=n,tag=e['tag'],first=steps[0].frame,changes=values))
    print('CAUSAL PASS',n,values,flush=True)


if __name__=='__main__':
    m=read(ROOT/'manifest.json')
    splits(m,read(WEB/'groups-10k.json'))
    if 'causal' in sys.argv:causal()
    inspect(WEB/'preview',False)
    for row in read(WEB/'group-results.json'):
        folder=WEB/('g'+str(row['group']))
        inspect(folder,True)
        assert row['metrics']==read(folder/'metrics.json')
