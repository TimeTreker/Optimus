"""Track misses at the original deadline. Offline reference is used only to pick sites."""
import csv
from collections import Counter,defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import torch,cv2
from acs_staged import ROOT,WEB,read,save
from acs_v12_labels import Stream
from acs_v111_review import decode
from acs_native_stream import relative
from acs_native_data import VIEWS
from acs_v112 import geometry,XY
from labels_acs_v112 import cloud
OLD=Path('/v117/web/selective/validation')


def warp(xy,dst,src):
    dx,dy,a=relative(dst,src)
    c,s=np.cos(a),np.sin(a)
    return xy@np.array([[c,s],[-s,c]])+[dx,dy]


def scan(path):
    points=cloud(path)[:,:3].copy()
    points[:,1]*=-1
    return points


def footprint(s,f,e):
    points=scan(s.supervision.files[e.index])
    points[:,:2]=warp(points[:,:2],f.pose,e.pose)
    k,x,good=geometry(points)
    point=np.zeros(20000,bool)
    point[k[good]]=True
    return point


def run(task):
    e,miss=task
    tag=e['tag']
    clip=Stream(e,0,hold=-1,drop=False)
    history=[];rows=[]
    pubs={ev.index:(s.index,w.published) for s in clip.steps for w in s.writes for ev in w.items if ev.source==4}
    byframe=defaultdict(list)
    for r in miss:byframe[int(r['frame'])].append(r)
    for f in clip.steps:
        if f.reset:history=[]
        history.extend((ev,f.index) for w in f.writes if w.published<=f.deadline for ev in w.items if ev.source==4)
        history=[item for item in history if 0<=f.cap-item[0].cap<=550000]
        if f.frame not in byframe:continue
        i=f.index
        d=read(OLD/tag/f'{i}.json')
        assert d['frame']==f.frame and not f.live[4] and not d['fresh']
        stamps={ev.source:w.published for w in f.writes for ev in w.items if ev.index==i and ev.source<4}
        assert all(v<=f.deadline for v in stamps.values())
        bank=[(ev,receipt,footprint(clip,f,ev)) for ev,receipt in history]
        for r in byframe[f.frame]:
            k=int(r['key'])
            c=next(z for z in d['cells'] if z['k']==k)
            assert c['raised'] and (decode(d['masks']['trial'])[k]&3)==int(r['v17'])
            visible=[v for v in VIEWS if v in c.get('pixels',{})]
            aligned=near=delayed=recent=0
            age=None
            for ev,receipt,m in bank:
                assert ev.index<i
                if m[k]:
                    aligned+=1
                    delayed+=int(receipt>ev.index)
                    age=(f.cap-ev.cap)//1000
                    recent+=int(age<=250)
                near+=int(m.reshape(200,100)[k//100-1:k//100+2,k%100-1:k%100+2].any())
            maps=[]
            for j in range(max(0,i-5),i):
                p=clip.steps[j]
                if f.cap-p.cap>550000 or any(g.reset for g in clip.steps[j+1:i+1]):continue
                uv=np.floor((warp(XY[k],p.pose,f.pose)+20)/.4).astype(int)
                if (uv<0).any() or (uv>=[200,100]).any():continue
                prev=decode(read(OLD/tag/f'{j}.json')['masks']['trial'])
                maps.append(int((prev[uv[0]*100+uv[1]]&3)==2))
            pub=pubs.get(i)
            rows.append(dict(tag=tag,frame=f.frame,index=i,key=k,terrain=r['terrain'],height=float(r['height']),
               state=int(r['v17']),deadline_ms=(f.deadline-f.cap)/1000,
               publish_ms=(pub[1]-f.cap)/1000 if pub else None,received_at=pub[0] if pub else None,
               cameras=len(stamps),projected=','.join(visible),current_views=sum(VIEWS.index(v) in stamps for v in visible),
               scans=len(bank),same=aligned,near=near,late_history=delayed,recent=recent,age_ms=age,
               prior=sum(maps),last=maps[-1] if maps else 0,history=''.join(map(str,maps))))
    assert len(rows)==len(miss)
    return rows


def main():
    cv2.setNumThreads(1);torch.set_num_threads(1)
    m=read(ROOT/'manifest.json')
    db={e['tag']:e for e in m['train']}
    data=defaultdict(list)
    for r in csv.DictReader((OLD/'obstacles.csv').open()):
        if r['delivery']=='late':data[r['tag']].append(r)
    with ProcessPoolExecutor(max_workers=9,mp_context=get_context('fork')) as pool:
        rows=[v for batch in pool.map(run,[(db[k],x) for k,x in data.items()]) for v in batch]
    misses=[r for r in rows if r['state']!=2]
    assert len(misses)==42 and len(rows)==125
    for name,records in [('late',rows),('miss',misses)]:
        with (WEB/'audit'/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=records[0])
            w.writeheader()
            w.writerows(records)
    result={}
    for name,records in [('miss',misses),('free',[r for r in rows if r['state']==1]),('hit',[r for r in rows if r['state']==2])]:
        c=Counter(cells=len(records),frames=len({(v['tag'],v['frame']) for v in records}))
        for v in records:
            for k in ['same','near','prior','last','recent','current_views','late_history','publish_ms']:
                if v[k]:c[k]+=1
            c['multiple']+=int(v['same']>=2)
            c['all_views']+=int(v['cameras']==4)
            c[v['tag']]+=1
        result[name]=c
        print(name,c)
    save(WEB/'audit/report.json',dict(stats=result,rows=misses))


if __name__=='__main__':main()
