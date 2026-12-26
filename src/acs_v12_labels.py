"""V1.2 offline losses only. No truth transform, map or future packet enters Readout."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
import cv2
from scipy.spatial import cKDTree
from acs_native_data import DEADLINE, TICKS
from acs_native_stream import H,W,N,RIG
from acs_v12_local import LocalClip
from train_acs_native_points import outside_vehicle

# Cached map supervision is CARLA right-positive. The student uses left-positive.
BIN=8
GH,GW=H//2,W//2
CELLS=(np.indices((H,W)).reshape(2,-1).T+.5)*.4-20


@lru_cache(None)
def table(expert,key):
    root=('/out/labels-v2' if key in ('state','road','divider','index','supported')
          else '/expert-labels') if expert else '/out/extra'
    return np.load(Path(root)/(key+'.npy'),mmap_mode='r')


@lru_cache(None)
def reverse():
    ix=table(True,'index')
    back=np.full(len(table(True,'frame')),-1,dtype='i8')
    back[ix]=np.arange(len(ix))
    return back


def ids(e):
    expert=e['name']=='expert'
    ix=np.arange(e['begin'],e['end'])
    scene=reverse()[ix] if expert else ix
    assert (scene>=0).all() and table(expert,'supported')[scene].all()
    return expert,ix,scene


def rot(yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s],[s,c]])


def correspondence(times):
    # The packet nearest to read+tick, never across a discontinuity or clip end.
    q=times[:,None]+DEADLINE+TICKS
    j=np.searchsorted(times,q).clip(0,len(times)-1)
    a=(j-1).clip(0)
    j=np.where(abs(times[a]-q)<abs(times[j]-q),a,j)
    part=np.r_[0,np.cumsum(np.diff(times)>150000)]
    ok=(abs(times[j]-q)<=50000)&(part[j]==part[:,None])&(q<=times[-1])
    return np.where(ok,j,-1)


def assignment(lines):
    # Spatial + direction indexing. Move coincident labels to the nearest free
    # spatial anchor of the same direction. No ranking or region quota.
    delta=lines[:,7]-lines[:,4]
    bearing=np.rint(np.arctan2(delta[:,1],delta[:,0])*BIN/(2*np.pi)).astype(int)%BIN
    mid=(lines[:,5]+lines[:,6])*.5
    cell=np.floor((mid+20)/.8).astype(int)
    used=set()
    for k,(x,y) in enumerate(cell):
        if not (0<=x<GH and 0<=y<GW):
            raise ValueError('lane midpoint outside BEV')
        r=0
        while (x,y,bearing[k]) in used:
            r+=1
            x0,y0=cell[k]
            x,y=next(((u,v) for u in range(max(0,x0-r),min(GH,x0+r+1))
                      for v in range(max(0,y0-r),min(GW,y0+r+1))
                      if (u,v,bearing[k]) not in used),(x,y))
        used.add((x,y,bearing[k]))
        cell[k]=x,y
    return (cell[:,0]*GW+cell[:,1])*BIN+bearing


def flow_proxy(now,later,dt):
    # Mutual component matches in a common metric frame. Demand nearby
    # measured clearance before accepting a moving cluster.
    def components(state):
        mask=(state.reshape(H,W)==2).astype('u1')
        count,index,stats,center=cv2.connectedComponentsWithStats(cv2.dilate(mask,np.ones((3,3),'u1')))
        valid=np.flatnonzero((stats[:,4]>=12)&(stats[:,4]<=240)&(np.arange(count)>0))
        return index.ravel(),valid,center[valid,::-1],stats[valid,4]
    result=np.zeros((N,4),'f4')
    ia,a,x,u=components(now)
    ib,b,y,v=components(later)
    if not len(a) or not len(b):
        return result
    dist,j=cKDTree(y).query(x)
    same=(cKDTree(x).query(y)[1][j]==np.arange(len(x)))&(abs(np.log(v[j]/u))<.55)
    LUT=np.zeros((ia.max()+1,4),'f4')
    for k in np.where(same)[0]:
        off=(y[j[k]]-x[k])*.4
        speed=np.linalg.norm(off)/dt
        if speed<=.55:
            LUT[a[k],0]=1
        elif 1.6<speed<16 and ((ia==a[k])&(now==2)&np.isin(later,[1,3])).sum()>=2:
            LUT[a[k]]=[1,1,*(off/dt)]
    result[now==2]=LUT[ia[now==2]]
    return result


class Labels:
    def __init__(self,e,files,steps,times,transform):
        self.e=e
        self.expert,self.ix,self.scene=ids(e)
        assert np.array_equal(table(self.expert,'frame')[self.ix],[f.frame for f in steps])
        self.files=[Path(e['folder'])/p['lidar'] for p in files]
        self.transform=transform
        self.times=times
        self.future=correspondence(times)
        self.usable=np.r_[np.diff(times)<=150000,False]
        self.returns=lru_cache(52)(self.scan)

    def scan(self,k):
        raw=outside_vehicle(np.load(self.files[k],allow_pickle=False)).copy()
        raw[:,:3]+=np.asarray(RIG['lidar']['mount']['xyz_m'],'f4')
        # Sparse, verified surface classes at measured endpoints. Do not
        # generate free cells from camera background or gaps between rays.
        ij=np.floor((raw[:,:2]+[8,16])/[36/64,32/64]).astype(int)
        inside=((ij>=0)&(ij<64)).all(1)
        state=np.zeros(len(raw),'u1')
        state[inside]=table(self.expert,'state')[self.scene[k]][tuple(ij[inside].T)]
        # Off-chart surfaces have no road-class annotation. Use only stable
        # low returns for unoccupied space and repeated raised returns for
        # obstacles, relative to a locally fitted ground plane.
        from export_town15_training_camera_viewer import RoadElevation
        elev=RoadElevation(raw-np.array([*RIG['lidar']['mount']['xyz_m'],0.],'f4'),RIG['lidar'],np.eye(4))
        if not elev.fallback:
            z=raw[:,2]-elev(raw[:,:2])
            near=~inside&(np.linalg.norm(raw[:,:2],axis=1)<36.)
            state[near&(abs(z)<.12)]=1
            _,group=np.unique(np.floor(raw[:,:2]/.4),axis=0,return_inverse=True)
            group=group.reshape(-1)
            count=np.bincount(group,weights=(z>.4)&(z<2.8))
            state[near&(count[group]>=2)&(z>.4)&(z<2.8)]=2
            state[near&(count[group]>0)&(state==1)]=0
        use=state>0
        return raw[use],state[use]

    def project(self,i,k,h):
        raw,value=self.returns(k)
        R,T=self.transform[i,h,:2],self.transform[i,h,2]
        xy=raw[:,:2]@R+T
        ij=np.floor((xy+20)/.4).astype('i8')
        ok=((ij>=0)&(ij<[H,W])).all(1)
        c=ij[ok,0]*W+ij[ok,1]
        field=np.zeros(N,'u1')
        field[c]=value[ok]
        field[c[value[ok]==2]]=2
        p=np.column_stack((xy[ok],raw[ok,2:],(xy[ok]+20)/.4-ij[ok]-.5,
                           np.linalg.norm(xy[ok],axis=1)))
        p=(p/[60.,20.,3.,1.,1.,1.,60.]).astype('f4')
        return field,p,c

    def batch(self,start,end):
        B=end-start
        state=np.zeros((B,7,N),'u1')
        valid=np.zeros((B,7),bool)
        flow=np.zeros((B,N,4),'f4')
        maps=np.zeros((B,N,4),'u1')
        count=table(self.expert,'lane_count')[self.ix[start:end]].astype(int)
        L=max(1,int(count.max()))
        centers=np.zeros((B,L,12,2),'f4')
        slot=np.zeros((B,L),'i8')
        links=np.zeros((B,2,L,L),bool)
        mask=np.zeros((B,L),bool)
        points,indices=[],[]
        for j,i in enumerate(range(start,end)):
            if not self.usable[i]:
                continue
            for h,k in enumerate([i,*self.future[i]]):
                if k<0:
                    continue
                valid[j,h]=True
                state[j,h],p,c=self.project(i,k,h)
                points.append(p)
                indices.append(c+N*(j*7+h))
            if valid[j,1]:
                flow[j]=flow_proxy(state[j,0],state[j,1],(self.times[self.future[i,0]]-self.times[i])*1e-6)
            R,T=self.transform[i,0,:2],self.transform[i,0,2]
            # Inverse map for dense labels only. Positive y in cached charts is right.
            uv=(CELLS-T)@R.T
            ij=np.floor((uv+[8,16])/[36/64,32/64]).astype(int)
            core=((ij>=0)&(ij<64)).all(1)
            maps[j,:,0]=core
            s=self.scene[i]
            road=table(self.expert,'road')[s]
            edge=cv2.morphologyEx(road.astype("u1"),cv2.MORPH_GRADIENT,np.ones((3,3),'u1'))
            divider=table(self.expert,'divider')[s]
            maps[j,core,1:]=np.stack([road,edge,divider],2)[tuple(ij[core].T)]
            a,n=self.ix[i],count[j]
            if n:
                centers[j,:n]=table(self.expert,'lane_geometry')[a,:n,0].astype('f4')@R+T
                slot[j,:n]=assignment(centers[j,:n])
                mask[j,:n]=True
                links[j,:,:n,:n]=table(self.expert,'lane_links')[a,:,:n,:n]
        return {k:torch.from_numpy(v) for k,v in dict(state=state,valid=valid,flow=flow,maps=maps,
            centers=centers,slot=slot,links=links,mask=mask,
            points=np.concatenate(points) if points else np.zeros((0,7),'f4'),
            indices=np.concatenate(indices) if indices else np.zeros(0,'i8')).items()}


class Stream(LocalClip):
    def __init__(self,e,epoch,*,supervise=True,**kwargs):
        super().__init__(e,epoch,**kwargs)
        for i,f in enumerate(self.steps):
            dt=(self.times[i]-self.times[i-1])*1e-6 if i else 0
            valid=i>0 and 0<dt<=.15 and not f.reset
            dv=12*(f.ego[0]-self.steps[i-1].ego[0])/dt if valid else 0.
            ax,ay=self.accel[i]
            f.motion=(float(np.clip(dv,-12,12))/6,float(valid),float(ax)/6,-float(ay)/6)
            assert np.isfinite(f.motion).all()
        self.supervision=Labels(e,self.files,self.steps,self.times,self.transform) if supervise else None
        del self.transform,self.accel

    def window(self,start,end,learn):
        raw,aux,y,valid=super().window(start,end,learn)
        labels=self.supervision.batch(start,end) if self.supervision else None
        return raw,aux,y,valid,labels
