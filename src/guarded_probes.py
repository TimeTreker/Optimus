"""Same images, history reset by clip, independent extrinsic streams before fusion."""
from functools import lru_cache
from pathlib import Path
import gzip
import json

import cv2
import numpy as np
import torch

from feature_slam import FeatureMap, MAP_RUNS
from metis_joint_data import CAMERAS, RIG
from metis_horizon_raster import HorizonRaster, SIZE, aggregate
from native_raster import Raster
from score_lidar_alignment import BIAS
from camera_calibration_hint import camera_parameters

SOURCES=('drifted','aligned','clean','submap')
VIEW=Path('/joint/viewer')


@lru_cache(12)
def projection(yaws):
    # Replace all camera orientations. LiDAR coordinates and the other intrinsics
    # are the supplied ones. No projection computed at a clean angle is reused.
    rig=dict(RIG)
    for name,yaw in zip(CAMERAS,yaws,strict=True):
        rig[name]=dict(rig[name],mount=dict(rig[name]['mount'],yaw_deg=float(yaw)))
    return Raster(rig,256),HorizonRaster(rig),camera_parameters(rig,CAMERAS)


def reproject(x,orientations):
    native=x['native'].clone()
    wide=x['wide'].clone()
    params=[]
    assert len(x['rgb'])==len(orientations)
    for i,angles in enumerate(orientations):
        r,h,rig=projection(tuple(angles))
        params.append(rig)
        images=np.ascontiguousarray(x['rgb'][i].numpy().transpose(0,2,3,1)[...,::-1])
        pixel=images.reshape(-1,3)[r.pixel]
        patch=native[i].numpy()
        patch[:,:,0]=pixel[:,:,1]
        patch[:,:,1]=(pixel[:,:,2].astype('i2')-pixel[:,:,0]+255)//2
        patch[:,:,2]=255
        patch[~r.mask,:3]=0
        rgb=cv2.remap(images.reshape(-1,480,3),*h.maps,cv2.INTER_NEAREST)
        raw=np.zeros((*SIZE,6),'u1')
        raw[:,:,0]=rgb[:,:,1]
        raw[:,:,1]=cv2.addWeighted(rgb[:,:,2],.5,rgb[:,:,0],-.5,127.5)
        raw[:,:,1][h.view<0]=0
        raw[:,:,2]=h.valid
        wide[i,:,:,:4]=torch.from_numpy(aggregate(raw)[:,:,:4])
    return dict(x,native=native,wide=wide,coarse=torch.stack(params))


class AlignmentProbe:
    def __init__(self,clip):
        tag=clip.e['tag']
        with gzip.open(VIEW/'alignment'/(tag+'.json.gz'),'rt') as f:
            data=json.load(f)
        assert data['sha']==clip.e['sha'] and data['tag']==tag
        assert [r['frame'] for r in data['rows']]==[r['frame'] for r in clip.rows]
        self.trace=data['rows']
        self.time=[v['sim_time_s'] for v in clip.rows]
        self.maps={k:FeatureMap(k) for k in MAP_RUNS}
        self.prev=clip.prev
        self.state={key:None for key in SOURCES}
        self.fixed=None
        angles=np.array([RIG[k]['mount']['yaw_deg'] for k in CAMERAS])
        shift=np.array([[[v['delta'] for v in t] for t in row['readings']] for row in self.trace])
        with gzip.open(VIEW/'submap'/(tag+'.json.gz'),'rt') as stream:
            history=json.load(stream)
        assert history['sha']==clip.e['sha'] and history['tag']==tag
        assert [r['frame'] for r in history['rows']]==[r['frame'] for r in clip.rows]
        static=np.array([[v['delta'] for v in row['readings'][1]] for row in history['rows']])
        self.angles={'submap':angles+BIAS[1]+static,'drifted':np.broadcast_to(angles+BIAS[1],(len(shift),4)),
                     'aligned':angles+BIAS[1]+shift[:,1],'clean':angles+shift[:,0]}

    def branches(self,net,x,out,start,end):
        camera=out['camera']
        block=net.camera_map
        # Control: same model, supplied calibration, fixed sensor support for all past writes.
        obs,mask=block.sample(camera['images'],camera['coarse'])
        lidar=x['lidar'][x['back'][:,1]].float()
        past,self.fixed=block.stream(net.scene.encoder,obs,mask,lidar,x['step'],self.fixed)
        past=torch.cat((out['history'],past),1)
        adjusted,_=block.estimate(camera['images'],camera['coarse'],lidar,past)
        y,visible=block.sample(camera['images'],adjusted)
        read,mass,_=block.attend(y,visible,lidar,past)
        weight=mass.sum(1).clamp(0,1)
        field=torch.cat(((y*mass).sum(1),read.sum(1),lidar*weight,weight),1)
        fixed=dict(delta=.25*block.integrate(field).tanh()*weight,mass=mass,past=past)
        scores={'fixed_write':block.refine(camera['before_read'],fixed)}
        frames=np.unique(np.r_[self.prev[start:end],np.arange(start,end)])
        trace={}
        for arm in SOURCES:
            probe=reproject(x,self.angles[arm][frames])
            p=net(probe,self.state[arm])
            self.state[arm]=p['memory']
            scores[arm]=p['fused']['traffic']['lanes']
            trace[arm]=p['camera']['adjusted'][...,3].rad2deg().tolist()
        mapping={}
        for k,slam in self.maps.items():
            scores[k],mapping[k],frames=slam.update(net,x,out,start,self.time[start:end])
            if frames:
                additions=torch.cat(frames).cpu().half().numpy()
        return scores,trace,mapping,additions
