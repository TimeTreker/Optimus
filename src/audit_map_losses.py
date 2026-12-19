"""Attribute lost reference edges to published lane IDs and distances, without training on them."""
import gzip
import json
from pathlib import Path
from collections import Counter
import numpy as np

from check_metis_query import load, matched, digest
from town15_fit_cache import atomic_json

PARENT=Path('/parent')
OLD=Path('/previous')
VIEW=Path('/joint/viewer')


def endpoint(role,r,old,new,truth):
    i=old['m'].index(r)
    slot=old['ids'][i]
    # Saved curves have cm precision. Original matches were calculated before rounding.
    a=np.asarray(old['p'][i],float)/100
    t=np.asarray(truth['p'][r],float)/100
    dist=lambda p: np.linalg.norm(p-t,axis=-1).mean(-1)
    item=dict(role=role,ref=r,slot=slot,before=round(float(dist(a)),4),matched=r in new['m'])
    if item['matched']:
        item['to']=new['ids'][new['m'].index(r)]
    if new['p']:
        item['nearest']=round(float(dist(np.array(new['p'])/100).min()),4)
    if slot not in new['ids']:
        return dict(item,cause='unpublished')
    j=new['ids'].index(slot)
    b=np.array(new['p'][j])/100
    mid=np.arange(1,len(t)-1)
    delta=b-a
    tangent=np.gradient(t,axis=0)
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-5)
    along=(delta*tangent).sum(1)
    lateral=tangent[:,0]*delta[:,1]-tangent[:,1]*delta[:,0]
    shift=np.linalg.norm(delta,axis=-1)
    d=float(dist(b))
    cause=('other_match' if new['m'][j]>=0 else 'above' if d>1.015 else
           'boundary' if d>=.985 else 'assignment')
    return dict(item,after=round(d,4),cause=cause,to=new['m'][j],
                along=round(float(np.abs(along).mean()),4),lateral=round(float(np.abs(lateral).mean()),4),
                interior=round(float(shift[mid].mean()),4),joint=round(float(shift[-1 if role=='up' else 0]),4),
                changes=np.round(shift,4).tolist())


def audit():
    prior=load(PARENT/'viewer/paired-summary.json')
    assert prior['frames']==9598 and digest(PARENT/'context.pt')==prior['sha']['context']
    losses=[]
    stats=Counter()
    endpoints=[]
    for e in prior['clips']:
        tag=e['tag']
        def rows(path,key):
            with gzip.open(path/'viewer'/key/(tag+'.json.gz'),'rt') as f:
                g=json.load(f)
            assert g['model']==prior['sha'][key] and g['step']==55040
            return g['rows']
        old=rows(PARENT,'context')
        base=rows(OLD,'base')
        for i,(d,b) in enumerate(zip(old,base,strict=True)):
            assert d['index']==i and d['frame']==b['frame'] and d['time']==b['time']
            off,on=d['without_read'],d['fused']
            before,after=matched(off),matched(on)
            stats.update(frames=1,gained=len(after-before),lost=len(before-after))
            for u,v in sorted(before-after):
                assert [u,v] in b['truth']['edges']
                repeat=[]
                for idx in (i-1,i+1):
                    if not 0<=idx<len(old):
                        repeat.append(None)
                        continue
                    # A diagnostic of persistence of the published slot pair, not a model input.
                    g=old[idx]['fused']
                    repeat.append(any(g['ids'][a]==off['ids'][off['m'].index(u)] and
                                      g['ids'][c]==off['ids'][off['m'].index(v)] and flag==1
                                      for a,c,flag in g['edges']))
                bad=[endpoint(role,r,off,on,b['truth']) for role,r in [('up',u),('down',v)] if r not in on['m']]
                stats['both' if len(bad)==2 else bad[0]['role'] if bad else 'link']+=1
                si,sj=(off['ids'][off['m'].index(r)] for r in [u,v])
                retained=any(on['ids'][a]==si and on['ids'][c]==sj for a,c,_ in on['edges'])
                endpoints.extend(bad)
                losses.append(dict(tag=tag,index=i,frame=d['frame'],time=d['time'],edge=[u,v],ids=[si,sj],
                                   lost=bad,adjacent=repeat,retained=retained))
    stats.update(affected=len({(v['tag'],v['index']) for v in losses}),
                 recordings=len({v['tag'] for v in losses}),retained=sum(v['retained'] for v in losses))
    assert stats['frames']==9598 and stats['lost']==90 and stats['gained']==51 and len(endpoints)==91
    common=[e for e in endpoints if 'after' in e]
    summary=dict(counts=stats,causes=Counter(e['cause'] for e in endpoints),
        movement={k:np.round(np.percentile([e[k] for e in common],[25,50,75,95]),4).tolist()
                  for k in ('before','after','along','lateral','interior','joint')},
        lateral=sum(e['lateral']>e['along'] for e in common),
        near=sum(e['before']>=.9 for e in endpoints),
        sha=prior['sha']['context'],observed=len(common))
    print(json.dumps(summary),flush=True)
    atomic_json(VIEW/'losses.json',dict(summary,losses=losses))


if __name__=='__main__':
    audit()
