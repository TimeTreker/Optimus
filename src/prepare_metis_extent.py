"""Isolated extended sensor shards and separate training-only spatial targets."""
from pathlib import Path
import os
import sys
import time
import multiprocessing as mp
import numpy as np
import torch
import cv2
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from train_metis_head_b import PARENT,V3,source,read,digest,atomic_json,OUT,SIX
from prepare_fusion5k import RIG,MANIFEST
from lane_graph_targets import LaneGraphTargets
from extend_metis_v3 import protected_geometry
from metis_head_fusion import read_map, ROOT as GRAPH
from native_raster import CAMERAS
import prepare_metis_native as native
from train_metis_native import restore
from metis_extent_raster import ExtendedRaster,aggregate,route_queries,CORE,SHAPE,SIZE,ORIGIN,SPAN,PITCH

ROOT=Path('/extent')
WEB=ROOT/'viewer'
CACHE=ROOT/'shards'
PARENT_RUN=native.ROOT
CHECKPOINT=PARENT_RUN/'fit'/'256-8.pt'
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


class SpatialLabels:
    """Offline supervision. Never referenced by feature construction or inference."""
    def __init__(self):
        coverage=read(Path('/prior/20261205T115901Z/coverage-37-report.json'))
        graph=LaneGraphTargets(Path('/maps/Town15.xodr'),coverage=coverage)
        assert graph.map_sha256==coverage['map_sha256']==MANIFEST['map_sha256']
        samples=[]
        starts={}
        for key,_,center,_,_,distances,_,start,_ in graph.records:
            if start:
                starts[key]=center[0]
            s=np.linspace(0.,distances[-1],max(2,1+int(np.ceil(distances[-1]/.22))))
            samples.append(np.stack([np.interp(s,distances,c) for c in center.T],axis=1))
        joins=[]
        for key,_,center,_,_,_,_,_,tail in graph.records:
            if tail:
                for succ in sorted(graph.links[key]):
                    if succ in starts:
                        joins.append((center[-1],starts[succ]))
        self.lanes=np.concatenate(samples)
        self.joins=np.asarray(joins)
        self.tree=cKDTree(self.lanes[:,:2])
        self.links=cKDTree(self.joins[:,0,:2])

    def __call__(self,pose):
        out=np.zeros((*SHAPE,2),'u1')
        origin=np.asarray(pose['xyz_m'])
        a=pose['yaw_rad']
        c,s=np.cos(a),np.sin(a)
        transform=np.asarray([[c,-s],[s,c]])
        for k,(tree,points) in enumerate(((self.tree,self.lanes),(self.links,self.joins))):
            idx=tree.query_ball_point(origin[:2],54.)
            if not idx:
                continue
            local=points[idx]-origin
            xy=np.floor(((local[...,:2]@transform)-ORIGIN)/PITCH).astype('i4')
            keep=((xy>=0)&(xy<SHAPE)).all(-1)&(np.abs(local[...,2])<=3.)
            if k:
                # Mark the outgoing end only if a successor's start is also in the field.
                keep=keep.all(1)
                xy=xy[:,0]
            x,y=xy[keep].T
            out[x,y,k]=1
        return out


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


@torch.inference_mode()
def frozen(tag,train):
    # Same teacher and frozen pre-threshold logits in every arm. No reference geometry.
    with np.load(native.CACHE/(tag+'.npz')) as d:
        batch=[torch.from_numpy(d[k]) for k in ('grid256','context','x','pair','r')]
        hidden=[]
        handle=model.head.lane.register_forward_hook(lambda m,a,h:hidden.append(h))
        try:
            offset,confidence,edge=model(*batch)
        finally:
            handle.remove()
        values=dict(h=hidden[0].numpy().astype('f2'),base=offset.numpy(),conf=confidence.numpy(),
                    edge=edge.numpy(),r=d['r'],pair=d['pair'],w=d['w'],
                    seen=((batch[0][...,2:5].numpy().max(axis=(1,2,3,4,5))>0)|(d['w']>0)))
        if train:
            values.update(y=d['y'],z=d['z'])
        return values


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
    assert line.distance(forbidden)>=68. and np.hypot(48.,24.)<68.
    data=read_map(name,e['index'])
    tokens=sensors(Path(e['folder']),rows,e['tag']==first)
    ids=route_queries(data,pose)
    values=frozen(tag,train)
    assert len(ids)==len(values['h'])==len(data['q'])
    assert ids.max(initial=-1)<len(rows)*np.prod(SHAPE)
    # Dev/test spatial targets are not stored. Only core ground truth is used in evaluation.
    counts=np.zeros(4,'i8')
    if train:
        labels=np.stack([supervisor(row['label_pose']) for row in rows])
        counts=np.r_[labels[:,CORE].sum((0,1)),labels[:,~CORE].sum((0,1))]
        values['labels']=np.packbits(labels,axis=None)
    pixel=int(np.count_nonzero(tokens[:,~CORE,4:6]))
    stats=[len(rows),len(ids),len(values['r']),pixel,*map(int,counts)]
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,grid=tokens,ids=ids,stats=stats,sha=e['sha'],teacher=teacher,**values)
    tmp.replace(path)
    return stats


def build(stage):
    global lock,forbidden,raster,model,supervisor,teacher,first
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    CACHE.mkdir(exist_ok=True)
    fit=stage in ('prepare','pilot')
    trial=stage in ('pilot','preview')
    assert read(GRAPH/'info.json')['upstream']==digest(SIX/'guard'/'policy.json')
    assert read(GRAPH/'info.json')['audit']==digest(OUT/'audit.json')
    assert read(PARENT_RUN/'fit'/'chosen.json')['epoch']==8
    if not trial:
        assert read(ROOT/'pilot-ok.json')['epochs']>=1
    entries=jobs(stage)
    first=entries[0]['tag'] if fit else ''
    if stage=='prepare':
        assert [e['tag'] for e in entries]==read(PARENT_RUN/'prepare.json')['tags']
    total=sum(e['end']-e['begin'] for e in entries)
    native.positions={'scale':np.load(PARENT/'poses.npy',mmap_mode='r'),
                      'expert':np.load(V3/'expert-poses.npy',mmap_mode='r')}
    native.table={name:tuple(source(name)(k) for k in ('frame','bev')) for name in set(e['name'] for e in entries)}
    lock=read(Path('/locks.json'))
    forbidden=protected_geometry(lock)
    raster=ExtendedRaster(RIG)
    model=restore(PARENT_RUN/'fit',256,8)
    teacher=digest(CHECKPOINT)
    supervisor=SpatialLabels() if fit else None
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
        assert summary[:3].tolist()==[444877,3955219,4021047]
    atomic_json(ROOT/(stage+'.json'),dict(tags=[e['tag'] for e in entries],counts=summary.tolist(),
                teacher=teacher,locked=6,shape=SIZE,window=[-8,48,-24,24]))


if __name__=='__main__':
    build(sys.argv[1])
