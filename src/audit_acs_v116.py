"""Before training, compare both read-only outputs with sensor evidence at the same index."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import cv2
import numpy as np
from audit_acs_v115 import Stream,WEB,ROOT,read,save,decode,cloud,native,current_scan
from returns_acs_v116 import Returns
from acs_v112 import XY,N

PREV=Path('/v115/web/g4')
ROUTES=(561,832)


def study(e):
    tag=e['tag']
    source=Stream(e,0,hold=-1,drop=False)
    mem=Returns()
    rows=[]
    cells=[]
    for f in source.steps:
        d=read(PREV/tag/f'{f.index}.json')
        assert f.frame==d['frame'] and d['fresh']==(current_scan(f) is not None)
        pts=native(cloud(source.supervision.files[f.index]))[1] if d['fresh'] else None
        k,x=mem.read(f,pts)
        g=np.zeros((N,18),'f4')
        g[k]=x
        t=decode(d['fixed'])
        a,b,base=[decode(d['masks'][n]) for n in ('previous','trial','frozen')]
        height=decode(d['heights']['trial'])/80.
        road=((t&32)>0)&((t&4)>0)&((t&3)>0)
        actual=(t&3)==2
        earlier=(a&3)==2
        later=(b&3)==2
        flat=(g[:,11]>0)&(abs(g[:,0])<=.12)&(g[:,1]<=.12)
        cluster=cv2.boxFilter(((base&3)==2).reshape(200,100).astype('f4'),-1,(3,3),normalize=False,borderType=cv2.BORDER_CONSTANT).ravel()-((base&3)==2)
        diag=road&~actual
        extra=diag&later&~earlier
        correct=road&actual&later
        loc=dict(tag=tag,path=e['path'],index=f.index,frame=f.frame)
        c=dict(valid=int(d['valid']),fresh=int(d['fresh']),a=int((diag&earlier).sum()),
               b=int((diag&later).sum()),gt=int((road&actual).sum()),tp=int(correct.sum()),
               added=int(extra.sum()),removed=int((diag&earlier&~later).sum()))
        assert c['a']==d['scores']['previous']['in_fp'] and c['b']==d['scores']['trial']['in_fp']
        c.update(down=int(c['a']<c['b']),up=int(c['a']>c['b']),changed=int(c['added']>0))
        features=dict(measured=g[:,12]>0,flat=flat,strict=flat&(abs(g[:,0])<.05)&(g[:,3]<.06),
                      near_edge=(t&8)>0,edge=(b&8)>0,pr=(b&4)>0,freelabel=(t&3)==1,near_raised=g[:,7]>=.4,
                      raised=g[:,13]>0,cluster=cluster>=3,hist=g[:,14]>0,past_flat=g[:,15]>0,repeat=g[:,15]>=2,
                      past_rise=g[:,16]>0,stable=flat&(g[:,15]>0)&(g[:,16]==0),
                      very_flat=flat&(abs(g[:,0])<.05)&(g[:,3]<.06)&(g[:,17]>=1)&(g[:,16]==0),
                      low=height<=.075,rear=XY[:,0]<0)
        for key,mask in [('extra',extra),('false',diag&later),('true',correct),('legacy',diag&later&earlier)]:
            for name,y in features.items():c[key+'_'+name]=int((mask&y).sum())
        for j in np.flatnonzero((diag|correct)&later):
            cells.append(dict(**loc,cell=j,x=round(XY[j,0],1),y=round(XY[j,1],1),group='true' if correct[j] else 'extra' if extra[j] else 'legacy',
                height=height[j],h=round(float(g[j,0]),4),sigma=round(float(g[j,3]),4),
                flat_history=g[j,15],raised_history=g[j,16],neighbours=int(cluster[j]),**{n:int(v[j]) for n,v in features.items()}))
        for name,z in [('a',a),('b',b)]:
            v=d['scores']['previous' if name=='a' else 'trial']
            for key in ('long','edge_gt','edge_pred','edge_hit','edge_valid'):c[name+'_'+key]=v[key]
        rows.append(dict(**loc,**c))
    return rows,cells


def main():
    cv2.setNumThreads(1)
    entries=[e for e in read(ROOT/'manifest.json')['dev'] if e['path'] in ROUTES]
    with ProcessPoolExecutor(max_workers=4) as pool:
        parts=list(pool.map(study,entries))
    rows=sum((p[0] for p in parts),[])
    cells=sum((p[1] for p in parts),[])
    assert len(rows)==sum(e['n'] for e in entries)
    assert len({(r['tag'],r['frame']) for r in rows})==len(rows)
    paths={}
    for path in (*ROUTES,'all'):
        sub=[r for r in rows if path=='all' or r['path']==path]
        s=Counter()
        for r in sub:
            if r['valid']:s.update({k:v for k,v in r.items() if k not in ('tag','frame','index','path')})
        assert s['added']-s['removed']==s['b']-s['a']
        assert s['b']-s['a']=={561:190,832:266,'all':456}[path]
        s['frames']=len(sub)
        paths[str(path)]=s
        print(path,dict(s),flush=True)
    dest=WEB/'audit'
    for name,data in [('frames',rows),('cells',cells)]:
        with (dest/(name+'.csv')).open('w') as fd:
            w=csv.DictWriter(fd,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    save(dest/'report.json',dict(total=paths.pop('all'),paths=paths))


if __name__=='__main__':main()
