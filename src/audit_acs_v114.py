"""Read-only, frame-paired audit before training. No model fitting on development labels."""
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from acs_v111_review import decode,Stream,read,save,WEB,ROOT
from acs_v112 import geometry,delivered,current_scan
from labels_acs_v112 import cloud
from train_acs_native_points import native

OLD=Path('/v113/web/g4')
DEST=WEB/'audit'


def zones(t):
    inside=(t&32)>0
    road=inside&((t&4)>0)
    free=inside&((t&3)==1)
    # Driving surface plus explicitly labelled free endpoints. Never remove
    # interior occupied cells from the region of interest.
    focus=road|free
    near=cv2.dilate(focus.reshape(200,100).astype('u1'),DISK).ravel()>0
    rim=(near|((t&8)>0))&~focus
    return focus,rim,~(focus|rim)


i,j=np.mgrid[-3:4,-3:4]
DISK=((i*i+j*j)<=9).astype('u1')


def study(e):
    tag=e['tag']
    source=Stream(e,0,hold=-1,drop=False)
    rows=[]
    for f in source.steps:
        d=read(OLD/tag/f'{f.index}.json')
        assert f.frame==d['frame'] and d['fresh']==(current_scan(f) is not None)
        t=decode(d['fixed'])
        current=decode(d['masks']['trial'])
        a=(decode(d['masks']['moving'])&3)==2
        b=(current&3)==2
        v=((t&32)>0)&((t&3)!=0)
        truth=(t&3)==2
        road=(t&4)>0
        edge=(t&8)>0
        free=(t&3)==1
        focus,rim,far=zones(t)
        add=v&b&~a
        sub=v&a&~b
        fp=add&~truth
        cnt=Counter(gt=int((v&truth).sum()),valid=int(v.any()),fresh=int(d['fresh'] and v.any()))
        for k,p in [('a',a),('b',b)]:
            cnt[k+'tp']=int((v&p&truth).sum())
            cnt[k+'fp']=int((v&p&~truth).sum())
            c=d['scores']['moving' if k=='a' else 'trial']
            assert (cnt[k+'tp'],cnt[k+'fp'])==(c['hit'],c['fp'])
        for name,m in [('added',fp),('removed',sub&~truth),('found',add&truth),('lost',sub&truth)]:
            for key,r in [('all',v),('road',road),('free',free),('focus',focus),('rim',rim),('far',far),
                          ('edge',edge),('state3',(t&3)==3),('late',not d['fresh'])]:
                cnt[name+'_'+key]=int((m&r).sum())
        support=np.zeros_like(a)
        high=support.copy()
        flat=support.copy()
        if d['fresh'] and fp.any():
            x=delivered(f,native(cloud(source.supervision.files[f.index]))[1])
            k,g,ok=geometry(x)
            support[k]=True
            high[k[ok]]=True
            flat[k[(abs(g[:,0])<=.12)&(g[:,1]<=.12)&(g[:,-1]>0)]]=True
        cnt.update(no_scan=int(fp.sum()) if not d['fresh'] else 0,
                   no_point=int((fp&~support).sum()) if d['fresh'] else 0,
                   raised=int((fp&high).sum()),flat=int((fp&flat).sum()),
                   ambiguous=int((fp&support&~flat&~high).sum()))
        assert cnt['added_all']==sum(cnt[z] for z in ('no_scan','no_point','raised','flat','ambiguous'))
        old=cnt['gt']+cnt['afp']
        new=cnt['gt']+cnt['bfp']
        cnt['comparable']=int(old>0 and new>0)
        cnt['down']=int(cnt['comparable'] and cnt['atp']*new>cnt['btp']*old)
        cnt['more_fp']=int(cnt['down'] and cnt['bfp']>cnt['afp'])
        cnt['fewer_tp']=int(cnt['down'] and cnt['btp']<cnt['atp'])
        rows.append(dict(tag=tag,index=f.index,frame=f.frame,path=e['path'],**cnt))
    print(tag,len(rows),flush=True)
    return rows


def main():
    cv2.setNumThreads(1)
    scores=read(OLD/'metrics.json')
    paths={}
    for v in read('/v113/web/final.json')['clips']:
        if v['split']!='new':continue
        p=v['path']
        item=scores['path-'+str(p)]
        def iou(c):return c['hit']/(c['occ']+c['fp'])
        if iou(item['trial'])<iou(item['moving']):paths[p]=Counter()
    assert len(paths)==10
    jobs=[e for e in read(ROOT/'manifest.json')['dev'] if e['path'] in paths]
    with ProcessPoolExecutor(8) as pool:
        rows=[v for r in pool.map(study,jobs) for v in r]
    with (DEST/'frames.csv').open('w') as fd:
        w=csv.DictWriter(fd,fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow(r)
            paths[r['path']].update({k:v for k,v in r.items() if k not in ('frame','index','path','tag')})
    for p,c in paths.items():
        for k,v in [('a','moving'),('b','trial')]:
            s=scores['path-'+str(p)][v]
            assert (s['hit'],s['fp'],s['occ'])==(c[k+'tp'],c[k+'fp'],c['gt'])
            c[k+'iou']=s['hit']/(s['occ']+s['fp'])
    t=sum(paths.values(),Counter())
    del t['aiou'],t['biou']
    save(DEST/'report.json',dict(rows=len(rows),clips=len(jobs),paths=paths,total=t))
    print('AUDITED',len(rows),len(jobs),t,flush=True)


if __name__=='__main__':main()
