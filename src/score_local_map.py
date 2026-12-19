"""Three separate streams of fixed camera yaw error. The ground truth is scoring-only."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import gzip
import json
import sys

import numpy as np
import torch
import cv2

from local_lidar_map import LocalMap
from bev_policy import relative_pose
from lidar_camera_alignment import CameraYaw,edge_response,silhouettes
from metis_joint_data import CAMERAS,RIG,splits,Clip
from town15_fit_cache import atomic_json

VIEW=Path('/joint/viewer')
FOLDER=VIEW/'submap'
SIGNS=np.array([1.,-1.,1.,-1.])
CASES=('nominal','positive','negative')
BIAS=np.stack((np.zeros(4),SIGNS,-SIGNS))


def clip_align(job):
    e,pilot=job
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    clip=Clip(e,None,inputs_only=True)
    stop=min(72,clip.size) if pilot else clip.size
    streams=[[CameraYaw() for _ in CAMERAS] for _ in CASES]
    local=LocalMap(RIG['lidar'])
    rows=[]
    for i,row in enumerate(clip.rows[:stop]):
        cloud=np.load(clip.folder/row['files']['lidar'],allow_pickle=False)
        motion=relative_pose(clip.rows[max(0,i-1)],row)
        points,support,added=local.observe(cloud,motion,row['sim_time_s'])
        assert support['past']<=min(10,i) and (i or not len(added))
        traces=[[] for _ in CASES]
        for v,name in enumerate(CAMERAS):
            response=edge_response(cv2.imread(str(clip.folder/row['files'][name])))
            cam=RIG[name]
            for j in range(len(CASES)):
                # Send only perturbed extrinsics into registration.
                m=dict(cam['mount'],yaw_deg=cam['mount']['yaw_deg']+BIAS[j,v])
                record=streams[j][v].observe(points,response,dict(cam,mount=m),m['yaw_deg'])
                traces[j].append(record)
        rows.append(dict(frame=row['frame'],readings=traces,stats=support,extra=np.rint(added*100).astype('i4').tolist()))
    data=dict(tag=e['tag'],sha=e['sha'],rows=rows)
    if not pilot:
        file=FOLDER/(e['tag']+'.json.gz')
        with gzip.open(file.with_suffix('.part'),'wt',compresslevel=1) as f:
            json.dump(data,f,separators=(',',':'))
        file.with_suffix('.part').replace(file)
    n=len(rows)
    match=[v['stats'] for v in rows if v['stats']['ok']]
    stats=dict(accepted=len(match),refined=sum(int(v['refined']) for v in match),
               before=sum(v['prior'] for v in match),after=sum(v['residual'] for v in match),
               raw=sum(v['stats']['raw'] for v in rows),points=sum(v['stats']['map_voxels'] for v in rows),
               added=sum(v['stats']['added'] for v in rows))
    def field(key):
        return np.array([[[item[key] for item in sample] for sample in row['readings']] for row in rows])
    changes=field('delta')
    return dict(tag=e['tag'],sha=e['sha'],stats=stats,frames=stop,errors=np.abs(changes+BIAS).sum(0).tolist(),
                enable=(changes!=0).sum(0).tolist(),counts=field('n')[:,0].sum(0).tolist(),
                raw=np.abs(field('peak')+BIAS).sum(0).tolist(),
                better=(np.abs(changes+BIAS)<np.abs(BIAS)).sum(0).tolist(),
                worse=(np.abs(changes+BIAS)>np.abs(BIAS)).sum(0).tolist())


def summarize(items):
    n=sum(e['frames'] for e in items)
    result={key:np.round(np.sum([e[key] for e in items],axis=0)/n,5).tolist()
            for key in ('errors','raw','enable','better','worse','counts')}
    return dict(frames=n,clips=items,**result)


def run(pilot):
    train,dev=splits()
    entries=train[::max(1,len(train)//10)][:10] if pilot else dev
    if not pilot:
        FOLDER.mkdir(exist_ok=True)
    items=[]
    with ProcessPoolExecutor(6 if pilot else 10) as pool:
        jobs=[pool.submit(clip_align,(e,pilot)) for e in entries]
        for job in as_completed(jobs):
            items.append(job.result())
            result=summarize(items)
            if not pilot:
                atomic_json(VIEW/'submap.json',result)
            print(items[-1]['tag'],result['frames'],flush=True)
    assert pilot or result['frames']==9598
    if pilot:
        atomic_json(VIEW/'submap-train.json',result)
    print({k:v for k,v in result.items() if k!='clips'},flush=True)


if __name__=='__main__':
    run(sys.argv[1]=='pilot')
