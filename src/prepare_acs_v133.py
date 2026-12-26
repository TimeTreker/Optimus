"""Offline only. Project measured endpoints into recorded semantic labels."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import os,sys,time
from pathlib import Path
import cv2
import numpy as np
import torch
from acs_v12_labels import Stream, RIG
from acs_native_data import VIEWS, load, save, read
from train_acs_native_points import project, outside_vehicle
from scope_acs_v131 import plan

TRIAL=Path('/trial')
PUBLIC=TRIAL/'web'
DEST=TRIAL/'semantics'
# Values are loss targets only. No class ID is supplied to the image encoder.
LUT=np.zeros(256,dtype='u1')
LUT[[1,2,3,4,5,6,9,10,25,28,29]]=1
LUT[12:20]=2
LUT[24]=3
LUT[7]=4
LUT[8]=5


def labels(cloud,folder,files):
    lab=np.zeros(len(cloud),'u1')
    score=np.zeros(len(cloud),'f4')
    for view in VIEWS:
        c=RIG[view]
        u,v,z=(x[0] for x in project(cloud[:,:3],c,[c['mount']['yaw_deg']]))
        ids=np.flatnonzero((z>.5)&(u>=0)&(u<480)&(v>=0)&(v<270))
        if not len(ids):continue
        im=cv2.imread(str(folder/files['semantic_'+view]),cv2.IMREAD_UNCHANGED)
        assert im is not None and im.shape==(270,480) and im.ndim==2 and im.max()<30
        x=u[ids].astype(int)
        y=v[ids].astype(int)
        k=y//4*120+x//4
        surface=np.full(68*120,np.inf,'f4')
        np.minimum.at(surface,k,z[ids])
        good=(z[ids]<=surface[k]+.25)
        cls=LUT[im[y,x]]
        weight=(1.-abs(u[ids]-240)/480)*good
        take=(weight>score[ids])&(cls!=0)
        lab[ids[take]]=cls[take]
        score[ids[take]]=weight[take]
    return lab


def export(e):
    out=DEST/(e['tag']+'.npz')
    if out.is_file():
        with np.load(out,allow_pickle=False) as z:
            assert z['sha'].item()==e['sha'] and len(z['offsets'])==e['n']+1
            return z['counts'].tolist()
    rows,_=load(e)
    n=len(rows)
    folder=Path(e['folder'])
    available='semantic_front' in rows[0]['files']
    offsets=[0]
    samples=[]
    stats=np.zeros(6,'i8')
    if available:
        clip=Stream(e,0,hold=-1,drop=False)
        for j,row in enumerate(rows):
            files=row['files']
            cloud=outside_vehicle(np.load(folder/files['lidar'],allow_pickle=False)).copy()
            cloud[:,:3]+=np.asarray(RIG['lidar']['mount']['xyz_m'],'f4')
            semantic=labels(cloud,folder,files)
            rt=clip.supervision.transform[j,0]
            xy=cloud[:,:2]@rt[:2]+rt[2]
            ij=np.floor((xy+20)/.4).astype('i8')
            valid=((ij>=0)&(ij<[200,100])).all(1)&(semantic>0)
            grid=np.zeros(20000,'u1')
            k=ij[valid,0]*100+ij[valid,1]
            np.maximum.at(grid,k,semantic[valid])
            idx=np.flatnonzero(grid)
            samples.append(np.stack([idx,grid[idx]],1).astype('u2'))
            stats+=np.bincount(grid[idx],minlength=6)
            offsets.append(offsets[-1]+len(idx))
    else:offsets=[0]*(n+1)
    counts=[n,n*int(available),*map(int,stats[1:])]
    tmp=out.with_suffix('.part')
    with tmp.open('wb') as fp:
        np.savez_compressed(fp,sha=e['sha'],offsets=np.asarray(offsets,'i4'),counts=counts,
            samples=np.concatenate(samples) if samples else np.empty((0,2),'u2'))
    tmp.replace(out)
    return counts


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    PUBLIC.mkdir(exist_ok=True)
    m,db,ix=plan()
    data=[db[t] for g in ix['groups'] for t in g['tags']]+[db[t] for t in ix['reserved']]+m['dev']
    assert len({e['tag'] for e in data})==len(data)==1853
    if sys.argv[1]=='mini':
        for e in [next(e for e in data if '/out/' in e['folder']),data[0]]:
            print('mini',e['tag'],export(e),flush=True)
    else:
        counts=Counter()
        start=time.time()
        fields=['frames','semantic','other','movable','paint','light','sign']
        with ProcessPoolExecutor(max_workers=14) as pool:
            for i,vec in enumerate(pool.map(export,data),1):
                counts.update(dict(zip(fields,vec)))
                if i%25==0 or i in (1,len(data)):
                    save(PUBLIC/'semantics.json',dict(done=i,total=len(data),counts=counts,seconds=time.time()-start))
                    print(i,dict(counts),flush=True)
        assert counts['frames']==440756+3894+9598
