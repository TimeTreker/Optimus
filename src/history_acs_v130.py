"""V1.18–30 online inputs. The only file reads here are of delivered sensor packets."""
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
import cv2
import numpy as np
from acs_native_data import VIEWS
from acs_native_stream import relative,RIG,outside_vehicle
from acs_v112 import geometry,XY,N,area_sum
from lidar_camera_alignment import project

SLOTS=5
WIDTH=10
DIM=68
KERNEL=np.ones((3,3),'u1')


def warp(xy,dst,src):
    dx,dy,a=relative(dst,src)
    c,s=np.cos(a),np.sin(a)
    return xy@np.array([[c,s],[-s,c]])+[dx,dy]


def measure(points):
    # Compute the local plane once per physical scan, and store actual peak XY.
    k,x,ok=geometry(points)
    uv=np.floor((points[:,:2]+20)/.4).astype(int)
    valid=np.flatnonzero(((uv>=0)&(uv<[200,100])).all(1))
    ids=uv[valid,0]*100+uv[valid,1]
    high=np.full(N,-np.inf)
    np.maximum.at(high,ids,points[valid,2])
    peak=np.zeros(N,int)
    sel=(high[ids]==points[valid,2])
    peak[ids[sel]]=valid[sel]
    flat=(x[:,11]>0)&(abs(x[:,0])<.10)&(x[:,1]<.12)&(x[:,3]<.07)
    return points[peak[k]],np.column_stack([np.ones(len(k)),ok,x[:,0].clip(-.25,3),x[:,1].clip(0,3),
        x[:,7],flat,x[:,3].clip(0,.2)*5,x[:,11]]).astype('f4')


def place(record,f):
    ev,read_at,(p,x)=record
    xy=warp(p[:,:2],f.pose,ev.pose)
    uv=np.floor((xy+20)/.4).astype(int)
    legal=((uv>=0)&(uv<[200,100])).all(1)
    key=uv[legal,0]*100+uv[legal,1]
    out=np.zeros((N,WIDTH),'f4')
    np.maximum.at(out[:,:8],key,x[legal])
    out[:,5]*=1-out[:,1]
    out[:,8]=area_sum(out[:,1],3)
    out[:,9]=(read_at>ev.index)
    z=np.zeros(N,'f4')
    h=legal&(x[:,1]>0)
    idx=uv[h,0]*100+uv[h,1]
    np.maximum.at(z,idx,p[h,2])
    return out,z


class History:
    def __init__(self,folder,files):
        self.folder=Path(folder)
        self.files=files
        self.scans={}
        self.views={}
        self.prev=None
        self.image=lru_cache(12)(self.open_image)

    def open_image(self,i,v):
        gray=cv2.imread(str(self.folder/self.files[i][v]),cv2.IMREAD_GRAYSCALE)
        assert gray is not None and gray.shape==(270,480)
        return cv2.GaussianBlur(gray,(5,5),1.).astype('f4')/255.

    def open_scan(self,i):
        p=outside_vehicle(np.load(self.folder/self.files[i]['lidar'],allow_pickle=False)).copy()
        p[:,:3]+=np.asarray(RIG['lidar']['mount']['xyz_m'],'f4')
        p[:,1]*=-1
        return measure(p[:,:3])

    def ingest(self,f):
        if f.reset or self.prev is None or f.index!=self.prev[0]+1 or not 0<f.cap-self.prev[1]<=150000:
            self.scans.clear();self.views.clear()
        self.prev=(f.index,f.cap)
        for store in (self.scans,self.views):
            for k in list(store):
                if f.cap-store[k][0].cap>550000:del store[k]
        for w in f.writes:
            if w.published>f.deadline:continue
            for ev in w.items:
                assert ev.index<=f.index and ev.cap<=w.cutoff<=w.published
                if not 0<=f.cap-ev.cap<=550000:continue
                store=self.scans if ev.source==4 else self.views
                key=ev.index if ev.source==4 else (ev.index,ev.source)
                store[key]=(ev,f.index,None)
        return f.index not in self.scans

    def project(self,k,z,f,ev):
        v=VIEWS[ev.source]
        xy=warp(XY[k],ev.pose,f.pose)
        pts=np.column_stack([xy[:,0],-xy[:,1],z])
        cam=RIG[v]
        u,vv,depth=[q[0] for q in project(pts,cam,[cam['mount']['yaw_deg']])]
        valid=(depth>1)&(u>=4)&(u<475)&(vv>=5)&(vv<264)
        j=np.flatnonzero(valid)
        a=np.zeros((len(k),5),'f4')
        if len(j):
            im=self.image(ev.index,v)
            px,py=np.rint(u[j]).astype(int),np.rint(vv[j]).astype(int)
            c=im[py,px]
            a[j]=np.column_stack([np.ones(len(j)),c,abs(im[py,px+3]-im[py,px-3]),
                                      abs(im[py+4,px]-im[py-4,px]),im[py+4,px]-c])
        return a

    def query(self,f):
        assert self.prev==(f.index,f.cap)
        bank=[]
        z=np.zeros(N,'f4')
        for i in sorted(self.scans,reverse=True):
            if i>=f.index:continue  # no current cloud even during masked training
            ev,receipt,record=self.scans[i]
            delta=f.cap-ev.cap
            slot=f.index-i-1
            if not 0<delta<=550000 or slot>=SLOTS:continue
            if record is None:
                self.scans[i]=(ev,receipt,self.open_scan(i))
            field,high=place(self.scans[i],f)
            bank.append((slot,field))
            z=np.maximum(z,high)
        empty=(np.empty(0,'i4'),np.empty((0,DIM),'f4'))
        if not bank:return empty
        possible=np.zeros(N,bool)
        for _,field in bank:possible|=field[:,8]>0
        k=np.flatnonzero(possible)
        if not len(k):return empty
        x=np.zeros((len(k),DIM),'f4')
        for slot,field in bank:
            x[:,slot*WIDTH:(slot+1)*WIDTH]=field[k]
        h=cv2.dilate(z.reshape(200,100),KERNEL).ravel()[k]
        at=np.where(z[k]>.1,z[k],h)
        height=np.clip(at*.65,.2,1.9)
        # Reproject a world-stationary hypothesis into current and older camera captures.
        # Images without a published event cannot enter this bank.
        now=np.zeros((len(k),5),'f4')
        hist=now.copy()
        for m in range(4):
            ev=self.views.get((f.index,m))
            if not ev:continue
            cur=self.project(k,height,f,ev[0])
            use=(cur[:,0]>0)&(now[:,0]==0)
            now[use]=cur[use]
            old=next((self.views[(f.index-j,m)] for j in (1,2) if (f.index-j,m) in self.views),None)
            if old and use.any():
                a=self.project(k,height,f,old[0])
                hist[use]=a[use]
        x[:,50:55]=now
        x[:,55:60]=hist
        x[:,60]=abs(now[:,1]-hist[:,1])*hist[:,0]
        x[:,61]=abs(now[:,2]-hist[:,2])*hist[:,0]
        x[:,62]=f.ego[0]
        x[:,63]=f.ego[1]
        x[:,64]=len(bank)/5
        x[:,65]=sum((f.index,j) in self.views for j in range(4))/4
        x[:,66]=np.linalg.norm(XY[k],axis=1)/40
        x[:,67]=np.clip(at,0,3)
        assert np.isfinite(x).all()
        return k,x
