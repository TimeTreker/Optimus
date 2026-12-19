"""Causal local scan matching and static support for sparse camera alignment.

Only scans acquired at or before the current timestamp enter the short local map.
A rejected localization yields no history. No pose, map, route or image labels.
"""
from collections import deque
import math
import numpy as np
from scipy.spatial import cKDTree

from lidar_camera_alignment import silhouettes


def voxel(p,size):
    if not len(p):
        return p
    cells=np.floor(p/np.asarray(size,dtype='f4')).astype('i8')
    keys=(cells[:,0]*4096+cells[:,1])*4096+cells[:,2]
    return p[np.sort(np.unique(keys,return_index=True)[1])]


def move(p,t):
    # Column-vector homogeneous transform, with each point represented as a row.
    out=p.copy()
    out[:,:2]=p[:,:2]@t[:2,:2].T+t[:2,2]
    return out


def prior(step):
    x,y,a=step
    c,s=math.cos(a),math.sin(a)
    return np.array([[c,s,-c*x-s*y],[-s,c,s*x-c*y],[0,0,1]],'f4')


def icp(map_points,current):
    # Robust, trimmed SE(2) scan-to-submap ICP with a held-out subset and a small
    # odometry trust region. Use 3D nearest neighbors to avoid matching across levels.
    I=np.eye(3,dtype='f4')
    stats=dict(ok=False,n=0,prior=None,residual=None,translation=0.,angle=0.)
    if min(len(map_points),len(current))<75:
        return I,stats
    tree=cKDTree(map_points)
    sample=current[::max(1,len(current)//1600)]
    a=np.arange(len(sample))%4!=0
    fit,test=sample[a],sample[~a]
    def error(points):
        d=tree.query(points,distance_upper_bound=.55)[0]
        return float(np.mean(np.minimum(d,.55)))
    initial=error(test)
    stats['prior']=round(initial,4)
    T=I.copy()
    for _ in range(4):
        p=move(fit,T)
        d,index=tree.query(p,distance_upper_bound=.55)
        valid=d<.55
        if valid.sum()<50 or valid.mean()<.3:
            return I,stats
        # Trim unstable correspondences and cap lateral influence of distant structures.
        keep=d<max(.08,float(np.quantile(d[valid],.8)))
        source=p[keep,:2].astype('f8')
        target=map_points[index[keep],:2]
        stats['n']=len(source)
        if len(source)<35 or np.linalg.norm(source.std(0))<2.5:
            return I,stats
        w=1./(1+(d[keep]/.18)**2)
        w/=w.sum()
        u=(source*w[:,None]).sum(0)
        v=(target*w[:,None]).sum(0)
        x,y=(source-u).T
        X,Y=(target-v).T
        theta=math.atan2((w*(x*Y-y*X)).sum(),(w*(x*X+y*Y)).sum())
        c,s=math.cos(theta),math.sin(theta)
        r=np.array([[c,-s],[s,c]])
        inc=I.copy()
        inc[:2,:2]=r
        inc[:2,2]=v-r@u
        T=inc@T
    final=error(move(test,T))
    shift=float(np.linalg.norm(T[:2,2]))
    angle=abs(math.degrees(math.atan2(T[1,0],T[0,0])))
    stats.update(translation=round(shift,4),angle=round(angle,4))
    if initial>.34 or shift>.25 or angle>1.:
        return I,stats
    # Keep the wheel/gyro prior when ICP fails to improve held-out agreement.
    refine=final+.001<initial
    stats.update(ok=True,refined=refine,residual=round(final if refine else initial,4))
    return np.linalg.inv(T).astype('f4') if refine else I,stats


def visible(p,scan):
    if not len(p):
        return np.empty(0,bool)
    # Conservative 3-D depth test in the current laser frame.
    def pixel(x):
        az=(np.floor((np.degrees(np.arctan2(x[:,1],x[:,0]))+180)*2).astype('i4')%720)
        z=np.rint(np.degrees(np.arctan2(x[:,2],np.linalg.norm(x[:,:2],axis=1)))).astype('i4')
        return (z+45).clip(0,89)*720+az
    depths=np.full((90,720),100.,'f4')
    np.minimum.at(depths.ravel(),pixel(scan),np.linalg.norm(scan,axis=1))
    depth=np.minimum.reduce([np.roll(depths,d,axis=1) for d in (-1,0,1)])
    foreground=np.minimum.reduce([np.roll(depth,d,axis=0) for d in (-1,0,1)])
    return np.linalg.norm(p,axis=1)<=foreground.ravel()[pixel(p)]+.45


class LocalMap:
    def __init__(self,lidar):
        self.lidar=lidar
        self.mount=np.asarray(lidar['mount']['xyz_m'],'f4')
        self.frames=deque(maxlen=10)

    def observe(self,raw,step,stamp):
        if not np.isfinite(stamp):
            self.frames.clear()
            raise ValueError('invalid LiDAR timestamp')
        if not np.isfinite(step).all() or (self.frames and
                (stamp<=self.frames[-1][0] or stamp-self.frames[-1][0]>.35)):
            self.frames.clear()
            step=np.zeros(3)
        xyz=raw[:,:3]+self.mount
        current=voxel(xyz[(xyz[:,2]>.2)&(xyz[:,2]<5.)&(np.linalg.norm(xyz[:,:2],axis=1)>3.)],
                      [.25,.25,.35])
        edges=silhouettes(raw,self.lidar)
        while self.frames and stamp-self.frames[0][0]>1.05:
            self.frames.popleft()
        motion=prior(step)
        extra=np.empty((0,3),'f4')
        stats=dict(ok=False,n=0,prior=None,residual=None,translation=0.,angle=0.)
        accumulated=current
        if self.frames:
            mapped=[move(points,motion) for _,points,_,_ in self.frames]
            reference=voxel(np.concatenate(mapped),[.22,.22,.3])
            update,stats=icp(reference,current)
            if not stats['ok']:
                self.frames.clear()
            else:
                T=update@motion
                self.frames=deque(((t,move(points,T),move(e,T),T@where)
                                   for t,points,e,where in self.frames),maxlen=10)
                accumulated=voxel(np.concatenate([current]+[obs for _,obs,_,_ in self.frames]),
                                   [.20,.20,.3])
                old=[e for _,_,e,where in self.frames if np.linalg.norm(where[:2,2])>.12 or
                     abs(where[0,1])>.006]
                if old and len(current):
                    candidates=np.concatenate(old)
                    # Require support on a different scan at the current location.
                    # Reject stale objects, recently hidden surfaces and duplicate observations.
                    d=cKDTree(current).query(candidates,distance_upper_bound=.45)[0]
                    keep=(d<.45)&visible(candidates-self.mount,raw[:,:3])
                    if len(edges):
                        keep&=cKDTree(edges).query(candidates,distance_upper_bound=.14)[0]>.14
                    extra=voxel(candidates[keep],[.20,.20,.28])
        stats.update(raw=len(current),map_voxels=len(accumulated),edge_count=len(edges),
                     added=len(extra),past=len(self.frames))
        self.frames.append((stamp,current,edges,np.eye(3,dtype='f4')))
        return np.concatenate([edges,extra]),stats,extra
