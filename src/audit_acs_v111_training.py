"""Offline evidence stratification, restricted to the same first four training groups."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import torch
from audit_acs_v111 import surroundings
from acs_v111_review import WEB,ROOT,save,read,Stream
from acs_v110_evidence import current_scan,RIG,outside_vehicle
from acs_v12_labels import table,CELLS


def profile(e):
    clip=Stream(e,0,hold=-1,drop=False)
    y=clip.supervision
    stats=Counter()
    rows=[]
    for i,f in enumerate(clip.steps):
        if not y.usable[i]:continue
        stats.update(n=1)
        s=y.scene[i]
        # No detector output or dev statistics are consulted to select frames.
        native=table(y.expert,'state')[s]
        if not (native==2).any():continue
        states,_,_=y.project(i,i,0)
        rt=y.transform[i,0]
        ids=np.flatnonzero(states==2)
        uv=(CELLS[ids]-rt[2])@rt[:2].T
        rc=np.floor((uv+[8,16])/[36/64,32/64]).astype(int)
        keep=((rc>=0)&(rc<64)).all(1)
        road=table(y.expert,'road')[s]
        cells=ids[keep][road[tuple(rc[keep].T)]>0]
        if not len(cells):continue
        stats.update(occ=len(cells))
        raw=outside_vehicle(np.load(y.files[i],allow_pickle=False)).copy()
        raw[:,:3]+=np.asarray(RIG['lidar']['mount']['xyz_m'],'f4')
        rc=np.floor((raw[:,:2]@rt[:2]+rt[2]+20.)/.4).astype(int)
        pos=np.where(((rc>=0)&(rc<[200,100])).all(1),rc[:,0]*100+rc[:,1],-1)
        for k in cells:
            if not (pos==k).any():continue
            d=surroundings(raw,pos==k)
            h=d['height_local']
            if h is None:continue
            stats.update(fitted=1,flat=int(abs(h)<=.12))
            if not .30<=h<=2.9:continue
            stats.update(raised=1)
            rows.append(dict(index=i,frame=f.frame,k=int(k),fresh=current_scan(f) is not None,
                       h=h,hits=int((pos==k).sum()),x=round(float(CELLS[k,0]),1),y=round(float(CELLS[k,1]),1),pixels=d['pixels']))
    return dict(tag=e['tag'],stats=dict(stats),rows=rows)


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    ix=read(WEB/'groups-10k.json')
    m=read(ROOT/'manifest.json')
    assert m['locked']==6
    train={e['tag']:e for e in m['train']}
    inputs=[train[t] for g in ix['groups'][:4] for t in g['tags']]
    assert len(inputs)==163 and sum(e['n'] for e in inputs)==40000
    with ProcessPoolExecutor(max_workers=8) as pool:
        records=list(pool.map(profile,inputs))
    stats=sum([Counter(t['stats']) for t in records],Counter())
    usable=[t for t in records if t['rows']]
    print(stats,'clips',len(usable),[(t['tag'],len(t['rows'])) for t in usable][:24],flush=True)
    save(WEB/'train-cases.json',dict(totals=stats,clips=usable))
