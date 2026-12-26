"""Read-only analysis of the completed V1.13 comparison. No model calls."""
from collections import Counter,defaultdict
import numpy as np
from acs_staged import WEB,read,save
from acs_v111_review import decode
from check_acs_v113 import metrics
from evaluate_acs_v113 import COUNTS


def main():
    folder=WEB/'g4'
    rows=read(folder/'index.json')
    assert len(rows)==9598 and sum(r['valid'] for r in rows)==9555
    paired=read(folder/'paired.json')['new']['moving']
    parts=read(folder/'metrics.json')
    overall=defaultdict(Counter)
    catalog=[]
    clips=defaultdict(list)
    examples=defaultdict(list)
    for r in rows:
        tag=r['tag']
        if tag not in clips:
            catalog.append({k:r[k] for k in ['tag','split','path']})
        clips[tag].append(r)
        if not r['valid']:continue
        for name,c in r['scores'].items():overall[name].update(c)
        old,new=map(r['scores'].get,('moving','trial'))
        a,b=metrics(old),metrics(new)
        def add(k,value,task,prev,now):
            examples[k].append(dict(tag=tag,frame=r['frame'],path=r['path'],task=task,
                                    value=value,prev=prev,now=now))
        if r['split']=='new':
            add('road',b['road']-a['road'],'road',a['road'],b['road'])
            if new['occ']>=50:
                for path,k in [(377,'occupancy'),(311,'regression')]:
                    if r['path']==path:
                        sign=1 if path==377 else -1
                        add(k,sign*(b['occ']-a['occ']),'occ',a['occ'],b['occ'])
            if new['f_union']>=100:
                add('space',b['free']-a['free'],'free',a['free'],b['free'])
        if r['path']==832:
            add('inside',new['in_fp']-old['in_fp'],'inside',old['in_fp'],new['in_fp'])
            if (old.get('low_hit',0)>new.get('low_hit',0)):
                add('low',old['low_hit']-new['low_hit'],'inside',old['low_hit'],new['low_hit'])
    assert len(catalog)==43 and len(examples)==6
    for tag,items in clips.items():
        assert all(i==r['index'] for i,r in enumerate(items))
        save(folder/tag/'frames.json',items)
    for key in overall:
        assert overall[key]['n']==9555
    # Explain added false positives by true road and boundary membership,
    # evaluated only on known cells. Unknown predictions are counted separately.
    extra=defaultdict(Counter)
    for r in rows:
        if not r['valid']:continue
        d=read(folder/r['tag']/f"{r['index']}.json")
        y=decode(d['fixed'])
        a,b=[(decode(d['masks'][k])&3)==2 for k in ('moving','trial')]
        known=((y&32)>0)&((y&3)>0)
        road=(y&4)>0
        edge=(y&8)>0
        occ=(y&3)==2
        for key,mask in [('added',b&~a),('removed',a&~b)]:
            fp=mask&known&~occ
            c=Counter({key+'_fp':int(fp.sum()),key+'_road':int((fp&road).sum()),
                       key+'_road_edge':int((fp&road&edge).sum()),key+'_off':int((fp&~road).sum()),
                       key+'_true':int((mask&known&occ).sum())})
            for index in ['all',r['split'],'path-'+str(r['path'])]:
                extra[index].update(c)
    for k,blocks in [('all',overall),*((s,parts[s]) for s in COUNTS)]:
        c=extra[k]
        for label,target in [('fp','fp'),('road','in_fp'),('road_edge','edge_fp'),('true','hit')]:
            assert c['added_'+label]-c['removed_'+label]==blocks['trial'][target]-blocks['moving'][target]
    case={k:max(v,key=lambda x:x['value']) for k,v in examples.items()}
    print('cases',case)
    print('changes',extra['all'])
    save(WEB/'final.json',dict(overall=overall,paired=paired,clips=catalog,cases=case,changes=extra,
                              low_misses=examples['low']))


if __name__=='__main__':
    main()
