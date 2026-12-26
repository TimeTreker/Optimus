"""Offline label attribution, including zero-event frames. Never imported by the network."""
from collections import Counter
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from acs_v110_evidence import aligned,current_scan
from acs_native_stream import RIG,outside_vehicle
from acs_native_data import load
from acs_staged import ROOT,WEB,read
from acs_v12_labels import Stream,CELLS,table
from check_acs_v110_results import unpack
from train_acs_native_points import native
from project_road_camera import transform,mount_matrix
from export_town15_training_camera_viewer import RoadElevation
from freespace_targets import ORIGIN,STEP
from project_road_camera import ground_plane
from lidar_camera_alignment import project


def surroundings(raw,match):
    # Independent leave-cell-out check. Exclude central and immediate returns.
    pts=raw[match,:3]
    center=pts[:,:2].mean(0)
    distance=np.linalg.norm(raw[:,:2]-center,axis=1)
    local=raw[(distance>=.55)&(distance<=2.4)&~match,:3]
    out=dict(local_count=len(local),height_local=None,pixels={})
    for name in ('front','rear','left','right'):
        cam=RIG[name]
        u,v,z=[t[0] for t in project(pts,cam,[cam['mount']['yaw_deg']])]
        mask=(u>=0)&(u<480)&(v>=0)&(v<270)&(z>0)
        if mask.any():out['pixels'][name]=[int(round(u[mask].mean())),int(round(v[mask].mean()))]
    try:plane=ground_plane(local,minimum=14)
    except ValueError:return out
    res=pts[:,2]-(pts[:,:2]@plane[:2]+plane[2])
    q=local[:,:2]-center
    inlier=np.abs(local[:,2]-local[:,:2]@plane[:2]-plane[2])<=.06
    out['inliers']=int(inlier.sum())
    out['slope']=round(float(np.linalg.norm(plane[:2])),4)
    if inlier.sum()<14 or not ((q[inlier].min(0)<-.2)&(q[inlier].max(0)>.2)).all() or out['slope']>.25:return out
    out['height_local']=round(float(res.max()),4)
    out['flat']=bool(abs(res.max())<=.12)
    return out


def causes(clip,meta,i,f,truth,pred,cells):
    y=clip.supervision
    cloud=outside_vehicle(np.load(y.files[i],allow_pickle=False))
    lidar=RIG['lidar']
    pose=meta[i]['label_pose']
    h=transform([0,0,0],pitch_deg=pose.get('pitch_deg',0.),roll_deg=pose.get('roll_deg',0.))
    elev=RoadElevation(cloud,lidar,h)
    m=h@mount_matrix(lidar)
    points=cloud[:,:3]@m[:3,:3].T+m[:3,3]
    heights=points[:,2]-elev(points[:,:2])
    raised=(heights>=.30)&(heights<=2.9)
    # Rebuild source bins exactly and compare with the published 64x64 target.
    bins=lambda xy:np.floor((xy-ORIGIN)/STEP).astype(int)
    def indices(xy):
        rc=bins(xy)
        return np.where(((rc>=0)&(rc<64)).all(1),rc[:,0]*64+rc[:,1],4096)
    src=indices(points[:,:2])
    raw=cloud.copy()
    raw[:,:3]+=np.asarray(lidar['mount']['xyz_m'],'f4')
    assigned=indices(raw[:,:2])
    flags=np.r_[table(y.expert,'state')[y.scene[i]].reshape(-1),0]
    candidates=np.bincount(src[raised],minlength=4097)
    rt=y.transform[i,0]
    rc=np.floor((raw[:,:2]@rt[:2]+rt[2]+20.)/.4).astype(int)
    target=np.where(((rc>=0)&(rc<[200,100])).all(1),rc[:,0]*100+rc[:,1],-1)
    event=current_scan(f)
    received=np.full(len(cloud),-1)
    if event:
        keep,x,_=native(raw)
        _,idx,ok=aligned(x,f,event)
        received[keep[ok]]=idx[ok].numpy()
    counts=np.bincount(np.where(received>=0,received,20000),minlength=20001)
    result=[]
    for k in cells:
        match=target==k
        occ=match&(flags[assigned]==2)
        fresh=received==k
        nearby=(abs(received//100-k//100)<=1)&(abs(received%100-k%100)<=1)&(received>=0)
        p=assigned[occ]
        direct=int((raised&fresh).sum())
        n=int((raised&nearby).sum())
        cause=('late' if event is None else 'empty' if not counts[k] else 'multiple' if direct>=2
               else 'single' if direct else 'neighbor' if n else 'ground')
        value=lambda a:round(float(a.max()),4) if len(a) else None
        result.append(dict(k=int(k),x=round(float(CELLS[k,0]),1),y=round(float(CELLS[k,1]),1),
            pred=int(pred[k]&3),edge=int(bool(truth[k]&8)),road_pred=int(bool(pred[k]&4)),
            cause=cause,returns=int(counts[k]),raised=direct,nearby=n,ref_raised=int((match&raised).sum()),
            source_points=len(p),source_hits=int(max(candidates[p],default=0)),
            assignment_change=int((occ&(src!=assigned)).sum()),max_z=value(raw[fresh,2]),
            max_height=value(heights[fresh]),range_z=value(heights[nearby]),nominal=value(raw[match,2]),**surroundings(raw,match)))
    return result


def audit(base,save_result=False):
    torch.set_num_threads(1)
    frames=read(base/'frames.json')
    manifest=read(ROOT/'manifest.json')
    assert manifest['locked']==6 and len(frames)==904
    all_cases=[]
    clips={}
    for tag in ('dev-212','dev-119','dev-26','dev-691'):
        entry=next(v for v in manifest['dev'] if v['tag']==tag)
        clip=Stream(entry,0)
        meta,_=load(entry)
        rows=[r for r in frames if r['tag']==tag]
        assert len(rows)==len(clip.steps)
        totals=Counter()
        for i,(f,r) in enumerate(zip(clip.steps,rows)):
            assert f.frame==r['frame'] and i==r['index']
            d=read(base/tag/f'{i}.json')
            t,p=[unpack(d[name])[::-1,::-1].reshape(-1) for name in ('truth','pred')]
            core=(t&32)!=0
            road=core&((t&4)>0)
            occ=core&((t&3)==2)
            cells=np.flatnonzero(occ&road)
            a=Counter(n=1,valid=int(r['valid']),all_bad=int(((p&3==1)&occ).sum()),
                      inside=len(cells),bad=int((p[cells]&3==1).sum()),
                      correct=int((p[cells]&3==2).sum()),fp=int(((p&3==2)&road&((t&3)>0)&~occ).sum()))
            a.update(frames_bad=int(a['bad']>0),frames_occ=int(len(cells)>0))
            details=[]
            if len(cells):
                state,_,_=clip.supervision.project(i,i,0)
                assert np.array_equal(state[core],(t&3)[core])
                details=causes(clip,meta,i,f,t,p,cells)
                for v in details:
                    if v['pred']==1:
                        a.update({'bad_'+v['cause']:1,'bad_edge':v['edge'],'bad_pred_road':v['road_pred'],
                                  'bad_front':int(v['x']>=0),'bad_changed':int(v['assignment_change']>0),
                                  'bad_source':int(v['source_hits']>=2),'bad_gt_raised':int(v['ref_raised']>0)})
            totals.update(a)
            all_cases.append(dict(tag=tag,frame=f.frame,index=i,fresh=r['fresh'],valid=r['valid'],c=dict(a),cells=details))
        clips[tag]=dict(totals)
    assert sum(x['bad'] for x in clips.values())==200
    payload=json.dumps(dict(clips=clips,frames=all_cases),allow_nan=False)
    if save_result:
        dest=WEB/'attribution.json'
        assert not dest.exists()
        dest.with_suffix('.part').write_text(payload)
        dest.with_suffix('.part').replace(dest)
        print(clips)
    else:print(payload)


if __name__=='__main__':
    import sys
    audit(Path(sys.argv[1]),'--save' in sys.argv)
