"""Isolated extended sensor shards and separate training-only spatial targets."""
from pathlib import Path
import os
import sys
import time
import multiprocessing as mp
import numpy as np
import torch
import cv2
from shapely.geometry import LineString
from train_metis_head_b import PARENT,V3,source,read,digest,atomic_json,OUT,SIX
from prepare_fusion5k import RIG
from extend_metis_v3 import protected_geometry
from metis_head_fusion import ROOT as GRAPH
from native_raster import CAMERAS
import prepare_metis_native as native
from metis_horizon_labels import VectorLabels
from metis_horizon_raster import HorizonRaster,aggregate,CORE,SHAPE,SIZE

ROOT=Path('/horizon')
WEB=ROOT/'viewer'
CACHE=ROOT/'shards'
PARENT_RUN=Path('/extent')
CHECKPOINT=PARENT_RUN/'fit'/'focus-6.pt'
FIT=native.FIT
PILOT={'scale':4,'expert':2,'dev':5,'held':2,'fresh':1,'old':1}


def notify(key,text,**vals):
    print(text,flush=True)
    atomic_json(WEB/(key+'.json'),dict(text=text,updated=time.time(),**vals))


def jobs(stage):
    records=native.inventory()
    counts={}
    result=[]
    for rec in records:
        name=rec['name']
        i=counts.get(name,0)
        counts[name]=i+1
        if (name in FIT)!=(stage in ('prepare','pilot')):
            continue
        if stage in ('pilot','preview') and i>=PILOT[name]:
            continue
        result.append(rec)
    return result


def warm_files(folder,rows,key):
    # Queue a short read-ahead batch per sensor on the rotational data disk.
    for base in range(0,len(rows),48):
        paths=[folder/r['files'][key] for r in rows[base:base+48]]
        for path in paths:
            with path.open('rb') as f:
                os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_WILLNEED)
        yield from paths


def sensors(path,rows,example):
    n=len(rows)
    images=np.empty((n,4,270,480,3),'u1')
    for i,k in enumerate(CAMERAS):
        for j,p in enumerate(warm_files(path,rows,k)):
            images[j,i]=cv2.imread(str(p),cv2.IMREAD_COLOR)
    result=np.empty((n,*SHAPE,7),'u1')
    for j,p in enumerate(warm_files(path,rows,'lidar')):
        cloud=np.load(p,allow_pickle=False)
        dense=raster(images[j],cloud)
        result[j]=aggregate(dense)
        if example and j==n//2:
            pic=np.repeat(dense[:,:,:1],3,2)
            pic[dense[:,:,3]>0]=[235,212,23]
            pic[dense[:,:,4]>0]=[35,130,250]
            assert cv2.imwrite(str(WEB/'wide.png'),pic[::-1])
            assert cv2.imwrite(str(WEB/'front.jpg'),images[j,0])
    return result


def build_one(e):
    tag=e['tag']
    path=CACHE/(tag+'.npz')
    if path.is_file():
        with np.load(path) as old:
            assert old['sha'].item()==e['sha'] and old['teacher'].item()==teacher
            return old['stats'].tolist()
    name=e['name']
    train=name in FIT
    rows,pose,_=native.recorded(e)
    assert e['route'] not in lock['sites'] if 'route' in e else name=='old'
    line=LineString([r['label_pose']['xyz_m'][:2] for r in rows])
    assert line.distance(forbidden)>=68. and np.hypot(55.,32.)<68.
    assert len(rows)==len(pose)
    tokens=sensors(Path(e['folder']),rows,e['tag']==first)
    values={}
    counts=[0,0,0,0]
    if train:
        pairs=[supervisor(row['label_pose']) for row in rows]
        key=np.concatenate([v[0]+i*44*32*12 for i,v in enumerate(pairs)])
        q=np.concatenate([v[1] for v in pairs])
        center=q[:,3]
        core=((center>=(-8,-16))&(center<(28,16))).all(1)
        join=key%12<8
        counts=[int((mask&kind).sum()) for mask in (core,~core) for kind in (join,~join)]
        values.update(keys=key,labels=q)
        assert len(q)==len(key) and key.min()>=0 and key.max()<len(rows)*44*32*12
    stats=[len(rows),int(np.count_nonzero(tokens[:,~CORE,4:6])),len(rows)*int(CORE.sum()),
           int(np.count_nonzero(tokens[:,~CORE,2])),*counts]
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,grid=tokens,stats=stats,sha=e['sha'],teacher=teacher,**values)
    tmp.replace(path)
    return stats


def build(stage):
    global lock,forbidden,raster,supervisor,teacher,first
    torch.set_num_threads(1)
    os.nice(5)
    cv2.setNumThreads(1)
    CACHE.mkdir(exist_ok=True)
    fit=stage in ('prepare','pilot')
    trial=stage in ('pilot','preview')
    assert read(GRAPH/'info.json')['upstream']==digest(SIX/'guard'/'policy.json')
    assert read(GRAPH/'info.json')['audit']==digest(OUT/'audit.json')
    assert read(PARENT_RUN/'fit'/'chosen.json')['epoch']==6
    if not trial:
        assert read(ROOT/'pilot-ok.json')['epochs']>=1
    entries=jobs(stage)
    first=entries[0]['tag'] if fit else ''
    if stage in ('prepare','sample'):
        assert [e['tag'] for e in entries]==read(PARENT_RUN/(stage+'.json'))['tags']
    total=sum(e['end']-e['begin'] for e in entries)
    native.positions={'scale':np.load(PARENT/'poses.npy',mmap_mode='r'),
                      'expert':np.load(V3/'expert-poses.npy',mmap_mode='r')}
    native.table={name:tuple(source(name)(k) for k in ('frame','bev')) for name in set(e['name'] for e in entries)}
    lock=read(Path('/locks.json'))
    forbidden=protected_geometry(lock)
    raster=HorizonRaster(RIG)
    teacher=digest(CHECKPOINT)
    supervisor=VectorLabels() if fit else None
    summary=np.zeros(8,'i8')
    start=time.monotonic()
    prefix=('小样本' if trial else '全量')+('训练' if fit else '回放')
    def announce(i):
        notify(stage,f'{prefix} · 生成扩展视野　{summary[0]:,} / {total:,} 帧　{i} / {len(entries)} 段',
               frames=int(summary[0]),total=total,clips=i,counts=summary.tolist(),seconds=round(time.monotonic()-start,1))
    announce(0)
    with mp.get_context('fork').Pool(min(6,len(entries))) as pool:
        for j,rec in enumerate(pool.imap_unordered(build_one,entries),1):
            summary+=rec
            if j<=8 or j%5==0 or j==len(entries):
                announce(j)
    assert summary[0]==total and summary[3]>0
    if fit:
        assert (summary[4:]>0).all()
    if stage=='prepare':
        assert summary[0]==444877
    atomic_json(ROOT/(stage+'.json'),dict(tags=[e['tag'] for e in entries],counts=summary.tolist(),
                teacher=teacher,locked=6,shape=SIZE,window=[-32,55,-32,32]))


if __name__=='__main__':
    build(sys.argv[1])
