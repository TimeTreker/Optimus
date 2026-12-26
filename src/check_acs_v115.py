"""Round-trip every mask and compare the same, pre-declared route partition."""
from collections import Counter,defaultdict
import csv
import sys
import numpy as np
from evaluate_acs_v115 import WEB,OLD,SOURCES,counts,aggregate,decode,read,save
from check_acs_v113 import metrics
from audit_acs_v114 import zones


def stats(c):
    d=metrics(c)
    d['occ_precision']=c['hit']/(c['hit']+c['fp']) if c['hit']+c['fp'] else None
    for zone in ('focus','rim','far'):
        q=c[zone+'_tp']
        d[zone+'_iou']=q/(c[zone+'_gt']+c[zone+'_fp']) if c[zone+'_gt']+c[zone+'_fp'] else None
    return d


def compare(paths,parts,ref):
    rng=np.random.default_rng(114)
    values=defaultdict(list)
    for p in sorted(paths):
        items=parts['path-'+str(p)]
        a,b=stats(items[ref]),stats(items['trial'])
        for k,v in a.items():
            if v is not None and b[k] is not None:values[k].append(b[k]-v)
    result={}
    for k,x in values.items():
        sign=-1 if k in ('gap','bad','fp','height','high') else 1
        z=sign*np.asarray(x)
        draws=rng.choice(x,(5000,len(x))).mean(1)
        result[k]=dict(delta=float(np.mean(x)),n=len(x),improved=int((z>0).sum()),worse=int((z<0).sum()),
                       interval=np.quantile(draws,[.025,.975]).tolist() if len(x)>=5 else None)
    return result


def verify(row):
    g=row['group']
    root=WEB/f'g{g}'
    rows=read(root/'index.json')
    assert len(rows)==(1350 if g<4 else 9598)
    assert len({(r['tag'],r['frame']) for r in rows})==len(rows)
    assert sum(r['valid'] for r in rows)==(1344 if g<4 else 9555)
    assert aggregate(rows)==read(root/'metrics.json')==row['metrics']
    counter=defaultdict(Counter)
    areas=defaultdict(Counter)
    tile=None
    paths=defaultdict(Counter)
    for i,r in enumerate(rows):
        d=read(root/r['tag']/f"{r['index']}.json")
        assert all(d[k]==r[k] for k in ('frame','tag','index','valid','fresh','scores'))
        y=decode(d['fixed'])
        m={k:decode(d['masks'][k]) for k in SOURCES}
        assert np.array_equal(y,decode(read(OLD/r['tag']/f"{r['index']}.json")['fixed']))
        p,u=m['trial'],m['frozen']
        assert not ((p^u)&(4|16)).any()
        assert not (((p&3)==1)&((u&3)!=1)).any()
        assert not (((p&8)>0)&((u&8)==0)).any()
        if not r['fresh']:assert not ((p^u)&3).any()
        known=((y&32)>0)&((y&3)>0)
        if tile!=r['tag']:
            tile=r['tag']
            overlay=read(WEB/'areas'/(tile+'.json'))
        stamp,encoded=overlay[r['index']]
        assert stamp==r['frame']
        land=decode(encoded)
        # Static metadata is consulted only after paired inference.
        if r['valid']:
            for key,code in [('道路',4),('人行道',1),('路肩',2),('停车带',3),('其他',None)]:
                zone=known&(((land==0)|(land>4)) if code is None else land==code)
                truth=(y&3)==2
                areas[key]['known']+=int(zone.sum())
                areas[key]['gt']+=int((zone&truth).sum())
                for k in SOURCES:
                    pp=zone&((m[k]&3)==2)
                    areas[key][k+'_tp']+=int((pp&truth).sum())
                    areas[key][k+'_fp']+=int((pp&~truth).sum())
        for k in ['trial','uniform','guard','previous']:
            z=m[k]&3
            added=known&(z==2)&((u&3)!=2)
            rejected=known&(z!=2)&((u&3)==2)
            assert not (rejected&(z==1)).any()
            true=(y&3)==2
            c=Counter()
            for name,q in [('added',added),('rejected',rejected)]:
                c.update({name+'_true':int((q&true).sum()),name+'_false':int((q&~true).sum())})
            c['to_unknown']=int((rejected&(z==0)).sum())
            c['to_outside']=int((rejected&(z==3)).sum())
            c['free_delta']=int(((z==1)&known).sum())-int((((u&3)==1)&known).sum())
            counter[k].update(c)
            paths[str(r['path'])].update({k+'_'+t:s for t,s in c.items()})
        if r['valid']:
            for k in ('trial','uniform'):
                assert not ((((m[k]&3)==2)&((m['guard']&3)!=2))).any()
        if r['valid'] and i%31==0:
            for k in ('trial','uniform','previous'):
                assert not ((m[k]^u)&(4|16)).any()
        if i%31==0:
            for k in SOURCES:
                c=counts(y,m[k],d['cells'])
                assert all(d['scores'][k][q]==v for q,v in c.items())
    for n in SOURCES:
        for t,k in [('hit','tp'),('fp','fp')]:
            assert sum(a[n+'_'+k] for a in areas.values())==sum(r['scores'][n][t] for r in rows if r['valid'])
    save(root/'verified.json',dict(rows=len(rows),changes=counter,regions=areas,paths=paths))
    print('CHECKED',g,len(rows),counter['trial'],flush=True)
    return rows


if __name__=='__main__':
    for row in read(WEB/'group-results.json'):
        if 'all' in sys.argv or not (WEB/f"g{row['group']}"/'verified.json').exists():
            verify(row)
