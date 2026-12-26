"""Read-only paired audit of V1.14 vs V1.13 before the V1.15 experiment."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import cv2
import numpy as np
from audit_acs_v114 import Stream,WEB,ROOT,read,save,decode,zones,cloud,native,geometry,delivered,current_scan

PREV=Path('/v114/web/g4')
ROUTES=(318,328,377,736)


def study(e):
    source=Stream(e,0,hold=-1,drop=False)
    tag=e['tag']
    rows=[]
    for f in source.steps:
        d=read(PREV/tag/f'{f.index}.json')
        assert d['frame']==f.frame and d['fresh']==(current_scan(f) is not None)
        t=decode(d['fixed'])
        old,new,guard=[decode(d['masks'][k]) for k in ['frozen','trial','guard']]
        core=(t&32)>0
        valid=core&((t&3)!=0)
        truth=(t&3)==2
        a=(old&3)==2
        b=(new&3)==2
        rm=valid&a&~b
        add=valid&~a&b
        assert np.array_equal(add,valid&~a&((guard&3)==2))
        c=Counter(valid=int(core.any()),gt=int((truth&valid).sum()),fresh=int(d['fresh'] and core.any()))
        for k,m,key in [('a',a,'frozen'),('b',b,'trial')]:
            x=d['scores'][key]
            c[k+'tp']=int((m&valid&truth).sum())
            c[k+'fp']=int((m&valid&~truth).sum())
            assert c[k+'tp']==x['hit'] and c[k+'fp']==x['fp']
            for stat in ['long','edge_hit','edge_gt','edge_valid','edge_pred']:c[k+'_'+stat]=x[stat]
        c['added_tp']=int((add&truth).sum())
        c['added_fp']=int((add&~truth).sum())
        u=c['gt']+c['afp']
        v=c['gt']+c['bfp']
        c['common']=int(u>0 and v>0)
        c['down']=int(c['common'] and c['atp']*v>c['btp']*u)
        c['up']=int(c['common'] and c['atp']*v<c['btp']*u)
        c['more_fp']=int(c['down'] and c['bfp']>c['afp'])
        c['less_tp']=int(c['down'] and c['btp']<c['atp'])
        c['longer']=int(c['b_long']>c['a_long'])
        field=np.zeros((20000,12),dtype='f4')
        if rm.any():
            assert d['fresh']
            pts=delivered(f,native(cloud(source.supervision.files[f.index]))[1])
            ids,x,_=geometry(pts)
            field[ids]=x
            assert (field[rm,11]>0).all() and (abs(field[rm,0])<=.12).all()
        neighbours=cv2.boxFilter(a.reshape(200,100).astype('f4'),-1,(3,3),normalize=False,
                                 borderType=cv2.BORDER_CONSTANT).ravel()-a
        focus,rim,far=zones(t)
        for k,mask in [('lost',rm&truth),('removed',rm&~truth)]:
            for name,sub in [('total',True),('focus',focus),('rim',rim),('far',far),
                             ('outside',(new&3)==3),('unknown',(new&3)==0),
                             ('single',field[:,6]<1),('cluster',neighbours>=3),
                             ('raised_near',field[:,7]>=.4),('isolated',neighbours==0),
                             ('noisy',field[:,3]>.06),('thin',field[:,1]<.025),
                             ('flat_strict',abs(field[:,0])<.04),('edge',(old&8)>0)]:
                c[k+'_'+name]=int((mask&sub).sum())
        rows.append(dict(tag=tag,path=e['path'],index=f.index,frame=f.frame,**c))
    return rows


def main():
    cv2.setNumThreads(1)
    entries=[e for e in read(ROOT/'manifest.json')['dev'] if e['path'] in ROUTES]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=sum(pool.map(study,entries),[])
    assert len(rows)==sum(e['n'] for e in entries)
    assert len({(r['tag'],r['index']) for r in rows})==len(rows)
    summary=read(PREV/'metrics.json')
    groups={}
    for path in (*ROUTES,'all'):
        subset=[r for r in rows if path=='all' or r['path']==path]
        c=Counter()
        for r in subset:
            if r['valid']:c.update({k:v for k,v in r.items() if k not in ('tag','frame','path','index')})
        c['frames']=len(subset)
        for k,key in [('a','frozen'),('b','trial')]:
            if path!='all':
                prior=summary['path-'+str(path)][key]
                assert (c['valid'],c['gt'],c[k+'tp'],c[k+'fp'])==(prior['n'],prior['occ'],prior['hit'],prior['fp'])
            c[k+'iou']=c[k+'tp']/(c['gt']+c[k+'fp'])
        assert c['biou']<c['aiou']
        groups[path]=c
        print(path,c['frames'],c['down'],c['lost_total'],c['removed_total'],flush=True)
    dest=WEB/'audit'
    with (dest/'frames.csv').open('w') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save(dest/'report.json',dict(paths={str(k):groups[k] for k in ROUTES},total=groups['all']))
    print(groups['all'])


if __name__=='__main__':main()
