"""Offline, training-only vector labels for joins and local road segments."""
from pathlib import Path
import math
import numpy as np
from scipy.spatial import cKDTree
from lane_graph_targets import LaneGraphTargets
from prepare_fusion5k import MANIFEST,read
from metis_horizon_raster import ORIGIN,SPAN

HIGH=ORIGIN+SPAN


def interpolate(center,s,d):
    return np.stack([np.interp(d,s,v) for v in center.T],-1)


class VectorLabels:
    def __init__(self):
        coverage=read(Path('/prior/20261205T115901Z/coverage-37-report.json'))
        g=LaneGraphTargets(Path('/maps/Town15.xodr'),coverage=coverage)
        assert g.map_sha256==coverage['map_sha256']==MANIFEST['map_sha256']
        local=[]
        starts={}
        tails=[]
        for key,_,center,_,_,s,_,start,end in g.records:
            if s[-1]<1.:
                continue
            # Standalone directed fragments with a maximum 12 m support.
            if s[-1]>=3.:
                d=np.arange(1.5,s[-1]-1.49,2.)
                width=np.minimum(6.,np.minimum(d,s[-1]-d))
                local.append(interpolate(center,s,d[:,None]+width[:,None]*np.linspace(-1.,1.,7)))
            if start:
                starts[key]=(center,s)
            if end:
                tails.append((key,center,s))
        self.local=np.concatenate(local)
        self.near=cKDTree(self.local[:,3,:2])
        steps=np.arange(97)*.5
        pairs=[]
        lengths=[]
        for key,center,s in tails:
            for k in sorted(g.links[key]):
                if k not in starts:
                    continue
                other,dist=starts[k]
                if np.linalg.norm(center[-1]-other[0])>1.7:
                    continue
                pairs.append([interpolate(center,s,s[-1]-steps),interpolate(other,dist,steps)])
                lengths.append([math.ceil(s[-1]*2),math.ceil(dist[-1]*2)])
        self.pairs=np.array(pairs)
        self.length=np.minimum(96,np.array(lengths))
        self.joins=cKDTree(self.pairs[:,0,0,:2])

    def __call__(self,pose):
        # Conversion from world to ego coordinates only in this offline supervisor.
        origin=np.asarray(pose['xyz_m'])
        a=pose['yaw_rad']
        c,s=math.cos(a),math.sin(a)
        rot=np.array([[c,-s],[s,c]])
        ix=self.joins.query_ball_point(origin[:2],65.)
        allq=[]
        npair=0
        if len(ix):
            p=self.pairs[ix]-origin
            xy=p[...,:2]@rot
            valid=((xy>=ORIGIN)&(xy<HIGH)).all(-1)&(np.abs(p[...,2])<=3.)
            end=np.minimum(self.length[ix],np.where(valid.all(-1),96,(~valid).argmax(-1)-1))
            keep=np.where((end>=2).all(-1))[0]
            sub=np.rint(end[keep,:,None]*np.arange(1,4)/3.).astype('i4')
            seg=xy[keep[:,None,None],np.arange(2)[None,:,None],sub]
            mid=xy[keep,:,0].mean(1)
            allq.append(np.concatenate([seg[:,0,::-1],mid[:,None],seg[:,1]],axis=1))
            npair=len(mid)
        ix=self.near.query_ball_point(origin[:2],64.)
        if len(ix):
            p=self.local[ix]-origin
            xy=p[...,:2]@rot
            good=((xy>=ORIGIN)&(xy<HIGH)).all((1,2))&(np.abs(p[...,2])<=3.).all(1)
            allq.append(xy[good])
        if not allq:
            return np.empty(0,'i4'),np.empty((0,7,2),'f2')
        q=np.concatenate(allq)
        xy=np.floor((q[:,3]-ORIGIN)*.5).astype('i4')
        d=q[:,4]-q[:,2]
        angle=np.arctan2(d[:,1],d[:,0])/(np.pi*2)
        group=np.where(np.arange(len(q))<npair,np.rint(angle*8)%8,8+np.rint(angle*4)%4)
        keys=(xy[:,0]*32+xy[:,1])*12+group.astype('i4')
        # Keep the closest to the cell center in each angular slot.
        error=np.sum((q[:,3]-ORIGIN-xy*2-1.)**2,1)
        order=np.lexsort((error,keys))
        keep=order[np.r_[True,np.diff(keys[order])!=0]] if len(q) else order
        return keys[keep].astype('i4'),q[keep].astype('f2')
