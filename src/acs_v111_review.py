"""Same 904 development frames as V1.10. Area, road-only confusion and missing boundary runs."""
from collections import Counter
from pathlib import Path
import time
import cv2
import torch
import numpy as np
from acs_v110_review import Review,WEB,ROOT,Stream,read,save,amp,attach,summarize
from check_acs_v110_results import unpack

BASE=Path('/v110/web/locked4')


def continuity(core,road,edge,pred):
    # Follow ordered reference road contours. A gap ends at a hit or at the crop.
    gt=(core&road).reshape(200,100).astype('u1')
    hit=cv2.dilate((core&pred).reshape(200,100).astype('u1'),cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))
    contours,_=cv2.findContours(gt,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    result=Counter(samples=0,gap=0,long=0,runs=0,worst=0)
    for line in contours:
        x,y=line[:,0].T
        if len(x)<2:continue
        keep=edge[y*100+x]&core[y*100+x]
        m=keep&(hit[y,x]==0)
        result['samples']+=int(keep.sum())
        result['gap']+=int(m.sum())
        if m.any():
            # Five consecutive steps correspond to at least 2 m of lattice path.
            start=0 if m.all() else int(np.argmin(m))
            cuts=np.diff(np.r_[0,np.roll(m,-start),0].astype(int))
            spans=np.where(cuts<0)[0]-np.where(cuts>0)[0]
            result['runs']+=int((spans>=5).sum())
            result['long']+=int(spans[spans>=5].sum())
            result['worst']=max(result['worst'],int(spans.max()))
    return result


def extra(t,p):
    core=(t&32)>0
    road=(t&4)>0
    edge=(t&8)>0
    occ=core&road&((t&3)==2)
    state=p&3
    c=continuity(core,road,edge,(p&8)>0)
    c.update(road_n=int(occ.sum()),road_hit=int((occ&(state==2)).sum()),
       road_bad=int((occ&(state==1)).sum()),road_fp=int((core&road&((t&3)>0)&~occ&(state==2)).sum()))
    return c


def decode(x):
    return unpack(x)[::-1,::-1].reshape(-1)


def augment(folder,old=False):
    rows=read(folder/'frames.json')
    totals={}
    refs=read(BASE/'frames.json')
    baseline=read(BASE/'complete.json')['results']['overall']
    top={}
    for i,r in enumerate(rows):
        f=refs[i]
        for k in ('frame','tag','index','valid','fresh'):assert r[k]==f[k]
        if not r['valid']:continue
        path=Path(r['tag'])/(str(r['index'])+'.json')
        v=read(folder/path)
        u=read(BASE/path)
        assert v['truth']==u['truth']
        t=decode(v['truth'])
        p=decode(v['pred'])
        b=decode(u['pred'])
        assert not ((p^b)&(4|16)).any()
        assert not (((b&8)>0)&((p&8)==0)).any()
        assert not (((b&3)==2)&((p&3)!=2)).any()
        c=extra(t,p)
        for key in ('overall',r['tag'],'lidar' if r['fresh'] else 'late'):
            totals.setdefault(key,Counter()).update(c)
            top[key]=max(top.get(key,0),c['worst'])
        r['spatial']=dict(c)
    for k in totals:totals[k]['worst']=top[k]
    if old:
        assert totals['overall']['road_bad']==200 and totals['overall']['road_n']==367
        save(WEB/'reference.json',dict(scores=totals,rows=rows,overall=baseline))
    else:
        save(folder/'frames.json',rows)
    return totals


@torch.no_grad()
def evaluate(net,head,dev,ix,g,report,interrupt,quick=False):
    name='smoke' if quick else 'trial'+str(g)
    review=Review(name,4)
    entries={e['tag']:e for e in dev}
    head.eval()
    for tag in ix['quick']:
        e=entries[tag]
        state=None
        for _,_,(raw,_,_,_,labels) in Stream(e,0).batches(n=10,learn=False):
            interrupt()
            attach(e,raw)
            with amp('cuda'):
                base=net(raw,state)
                state=base['state']
                pred=head(base)
            review.add(dict(surface=pred['surface'],chart=pred['chart'],observed=base['observed']),raw,labels,tag)
            del base,pred
            report('evaluate',dev_frames=len(review.rows))
            if quick:break
        if quick:break
    folder=review.folder
    save(folder/'frames.json',review.rows)
    ext=augment(folder)
    results={key:summarize(c) for key,c in review.counts.items()}
    if not quick:
        assert len(review.rows)==904 and results['overall']['n']==900
        ref=read(WEB/'reference.json')['overall']
        for k in ('road','road_coverage','road_spill','divider'):assert ref[k]==results['overall'][k]
    save(folder/'complete.json',dict(group=g,name=name,time=time.time(),results=results,extra=ext))
    head.train()
    return results,ext
