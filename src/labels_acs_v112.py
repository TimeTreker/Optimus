"""Offline patch to the original road surface labels. Not a network input."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys
import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
from acs_staged import WEB,ROOT,save,read
from acs_v12_labels import Stream,table,CELLS
from acs_v110_evidence import RIG,outside_vehicle,current_scan
from project_road_camera import ground_plane
from lidar_camera_alignment import project

REF=Path('/v111/web')
DEST=ROOT/'labels'


def datasets():
    m,ix=read(ROOT/'manifest.json'),read(WEB/'groups-10k.json')
    assert ix==read(REF/'groups-10k.json') and m['locked']==6
    db={e['tag']:e for e in m['train']+m['dev']}
    groups=[[db[t] for t in g['tags']] for g in ix['groups'][:4]]
    assert [sum(e['n'] for e in group) for group in groups]==[10000]*4
    assert len(set(e['tag'] for group in groups for e in group))==163
    assert set(ix['quick']).isdisjoint(e['tag'] for group in groups for e in group)
    return groups,[db[t] for t in ix['quick']]


def cloud(path):
    a=outside_vehicle(np.load(path,allow_pickle=False)).copy()
    a[:,:3]+=np.asarray(RIG['lidar']['mount']['xyz_m'],'f4')
    return a


def label_frame(y,i,raw):
    # Reference transforms are used only to place measurements on the scored lattice.
    rt=y.transform[i,0]
    rc=np.floor((raw[:,:2]@rt[:2]+rt[2]+20.)/.4).astype(int)
    pos=np.where(((rc>=0)&(rc<[200,100])).all(1),rc[:,0]*100+rc[:,1],-1)
    uv=(CELLS-rt[2])@rt[:2].T
    rc=np.floor((uv+[8,16])/[36/64,32/64]).astype(int)
    core=((rc>=0)&(rc<64)).all(1)
    road=np.zeros(20000,bool)
    road[core]=table(y.expert,'road')[y.scene[i]][tuple(rc[core].T)]>0
    old=y.project(i,i,0)[0]
    return pos,road,old


def refit(raw,match,tree,project_pixels=False):
    # RANSAC on an annulus around the measured cell, excluding the target.
    pts=raw[match,:3]
    center=pts[:,:2].mean(0)
    subset=tree.query_ball_point(center,2.4)
    if len(subset)<14:return None
    # Sort in original scan order to reproduce the seeded independent audit.
    subset=np.sort(subset)
    local=raw[subset,:3]
    local=local[(np.linalg.norm(local[:,:2]-center,axis=1)>=.55)&~match[subset]]
    try:plane=ground_plane(local,minimum=14)
    except ValueError:return None
    h=lambda p:p[:,2]-p[:,:2]@plane[:2]-plane[2]
    support=abs(h(local))<=.06
    q=local[support,:2]-center
    if len(q)<14 or np.linalg.norm(plane[:2])>.25:return None
    if not ((q.min(0)<-.2)&(q.max(0)>.2)).all():return None
    d=h(pts)
    # Cluster support uses actual heights against the same independent local plane.
    near=raw[tree.query_ball_point(center,.85)]
    z=h(near)
    repeat=int(((z>=.18)&(z<=2.9)).sum())
    flat=bool((abs(d)<=.12).all())
    raised=bool(.18<=d.max()<=2.9 and repeat>=2)
    pixels={}
    if project_pixels:
        for name in ('front','rear','left','right'):
            cam=RIG[name]
            u,v,depth=[x[0] for x in project(pts,cam,[cam['mount']['yaw_deg']])]
            ok=(u>=0)&(u<480)&(v>=0)&(v<270)&(depth>0)
            if ok.any():pixels[name]=[int(round(u[ok].mean())),int(round(v[ok].mean()))]
    return dict(h=round(float(d.max()),4),lo=round(float(d.min()),4),support=len(q),
                repeat=repeat,flat=flat,raised=raised,pixels=pixels)


def repair(y,i,raw,pixels=False):
    pos,road,old=label_frame(y,i,raw)
    sel=np.flatnonzero((pos>=0)&road[pos]&(raw[:,2]<3.5))
    tree=cKDTree(raw[:,:2])
    # Conservative screening for new low obstacles. Always refit existing road positives.
    pairs=cKDTree(raw[sel,:2]).sparse_distance_matrix(tree,2.4,output_type='coo_matrix')
    ok=pairs.data>=.55
    low=np.full(len(sel),np.inf)
    np.minimum.at(low,pairs.row[ok],raw[pairs.col[ok],2])
    possible=pos[sel[raw[sel,2]-low>=.18]]
    occ=np.flatnonzero(road&(old==2))
    edits=[]
    c=Counter(valid=1,measured=len(np.unique(pos[sel])),old=len(occ))
    for k in np.union1d(occ,possible):
        match=pos==k
        if not match.any():continue
        info=refit(raw,match,tree,pixels and old[k]==2)
        before=after=int(old[k])
        if info and info['flat'] and before==2:
            after=1
            c.update(flat=1,rear=int(CELLS[k,0]<0))
        elif info and info['raised']:
            after=2
            low=info['h']<.4
            c.update(confirmed=1,low=int(low),added=int(before!=2),new_low=int(low and before!=2))
        elif before==2:
            c.update(uncertain=1)
        else:continue
        edits.append(dict(k=int(k),old=before,new=after,**(info or {})))
    c['corrected']=c['old']-c['flat']+c['added']
    assert c['corrected']==c['confirmed']+c['uncertain']
    return edits,c


def run(e,quick=False):
    tag=e['tag']
    path=DEST/(tag+'.json')
    if path.exists() and not quick:
        r=read(path)
        assert r['sha']==e['sha'] and len(r['rows'])==e['n']
        return r['counts']
    s=Stream(e,0,hold=-1,drop=False)
    y=s.supervision
    rows=[]
    counts=Counter()
    for i,f in enumerate(s.steps):
        if quick and not 7631<=f.frame<=7649:continue
        edits=[]
        if y.usable[i]:
            edits,c=repair(y,i,cloud(y.files[i]),tag.startswith('dev-'))
            counts.update(c)
        rows.append(dict(i=i,frame=f.frame,fresh=current_scan(f) is not None,valid=bool(y.usable[i]),cells=edits))
    result=dict(tag=tag,sha=e['sha'],counts=dict(counts),rows=rows)
    if quick:
        assert counts['flat']>0 and counts['rear']==counts['flat']
        save(WEB/'label-smoke.json',result)
    else:save(path,result)
    return dict(counts)


def test():
    # A slope change behind the car, a 22 cm block, isolated and unsupported returns.
    raw=np.array([[x,y,.08*x+.03*y,1.] for x in np.arange(-8.,-2.,.25) for y in np.arange(-3.,3.,.25)])
    m=(abs(raw[:,0]+5)<.2)&(abs(raw[:,1])<.2)
    a=np.vstack([raw,[-5.03,0,-.40,1.]])
    m=np.r_[m,True]
    t=cKDTree(a[:,:2])
    assert refit(a,m,t)['flat']
    a[m,2]+=.22
    assert refit(a,m,t)['raised']
    a[-1,2]-=.22
    assert not refit(a,m,t)['raised']
    assert refit(a[m],np.ones(2,bool),cKDTree(a[m,:2])) is None


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    groups,dev=datasets()
    test()
    if sys.argv[1]=='sample':
        print('sample',run(next(e for e in dev if e['tag']=='dev-212'),True))
    else:
        assert (WEB/'label-smoke.json').exists()
        inputs=dev+sum(groups,[])
        counts={}
        with ProcessPoolExecutor(max_workers=18) as pool:
            for e,c in zip(inputs,pool.map(run,inputs)):
                counts[e['tag']]=c
                if len(counts)<=4 or len(counts)%10==0:print(len(counts),e['tag'],c)
                save(WEB/'label-progress.json',dict(done=len(counts),total=len(inputs)))
        def aggregate(entries):return dict(sum((Counter(counts[e['tag']]) for e in entries),Counter()))
        report=dict(train=aggregate(sum(groups,[])),dev=aggregate(dev),groups=list(map(aggregate,groups)),clips=counts)
        print(report['train'],report['dev'])
        assert report['train']['old']==28123 and report['dev']['old']==367
        save(WEB/'labels.json',report)
