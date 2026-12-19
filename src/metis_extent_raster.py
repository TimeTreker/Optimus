"""Native wide-FOV camera and LiDAR raster. No pose labels or map inputs."""
import math
import cv2
import numpy as np
from bev_policy import CAMERAS

ORIGIN=np.array([-8.,-24.],'f4')
SPAN=np.array([56.,48.],'f4')
SIZE=(400,384)
POOL=8
SHAPE=tuple(k//POOL for k in SIZE)
PITCH=SPAN/np.array(SHAPE,'f4')
CORE=np.zeros(SHAPE,bool)
CORE[:32,8:40]=True


def plane(shape=SIZE):
    return np.meshgrid(*(lo+(np.arange(n,dtype='f4')+.5)*(span/n)
                         for lo,span,n in zip(ORIGIN,SPAN,shape)),indexing='ij')


class ExtendedRaster:
    """Pick the view nearest its optical axis in overlaps, as in native_raster."""
    def __init__(self,rig):
        self.offset=np.asarray(rig['lidar']['mount']['xyz_m'],'f4')
        assert not any(rig['lidar']['mount'][k] for k in ('yaw_deg','pitch_deg'))
        x,y=plane()
        best=np.full(SIZE,np.inf,'f4')
        u_map=np.full(SIZE,-1,'f4')
        v_map=u_map.copy()
        self.view=np.full(SIZE,-1,'i1')
        for i,name in enumerate(CAMERAS):
            obj=rig[name]
            a=obj['attributes']
            w,h=int(a['image_size_x']),int(a['image_size_y'])
            assert (w,h)==(480,270)
            f=math.tan(math.radians(float(a['fov']))*.5)
            m=obj['mount']
            yaw,pitch=np.radians([m['yaw_deg'],m['pitch_deg']])
            dx,dy,z=m['xyz_m']
            along=(x-dx)*math.cos(yaw)+(y-dy)*math.sin(yaw)
            right=(y-dy)*math.cos(yaw)-(x-dx)*math.sin(yaw)
            depth=along*math.cos(pitch)-z*math.sin(pitch)
            u=right/np.maximum(.01,depth)/f
            v=(along*math.sin(pitch)+z*math.cos(pitch))/np.maximum(.01,depth)/f*(w/h)
            dist=u*u+v*v
            mask=(depth>.5)&(abs(u)<1)&(abs(v)<1)&(dist<best)
            self.view[mask]=i
            best[mask]=dist[mask]
            u_map[mask]=np.minimum(w-1,np.floor((u[mask]+1)*w/2))
            v_map[mask]=np.minimum(h-1,np.floor((v[mask]+1)*h/2))+i*h
        self.maps=cv2.convertMaps(u_map,v_map,cv2.CV_16SC2,nninterpolation=True)
        self.valid=np.uint8(self.view>=0)*255

    def __call__(self,images,cloud):
        assert images.shape==(4,270,480,3)
        bgr=cv2.remap(images.reshape(-1,480,3),*self.maps,cv2.INTER_NEAREST)
        raw=np.zeros((*SIZE,6),'u1')
        raw[:,:,0]=bgr[:,:,1]
        raw[:,:,1]=cv2.addWeighted(bgr[:,:,2],.5,bgr[:,:,0],-.5,127.5)
        raw[:,:,1][self.view<0]=0
        raw[:,:,2]=self.valid
        xyz=cloud[:,:3]+self.offset
        xy=np.floor((xyz[:,:2]-ORIGIN)*(np.array(SIZE,'f4')/SPAN)).astype('i4')
        keep=((xy>=0)&(xy<SIZE)).all(1)
        a,b=xy[keep].T
        raw[a,b,3+(xyz[keep,2]>.25).astype('i4')]=255
        np.maximum.at(raw[:,:,5],(a,b),np.rint(cloud[keep,3].clip(0,1)*255).astype('u1'))
        return raw


def aggregate(raw):
    """8x8 cells per token, without mixing spatial blocks or downsampling prior BEV."""
    h,w=SHAPE
    mean=cv2.resize(np.ascontiguousarray(raw[:,:,:3]),(w,h),interpolation=cv2.INTER_AREA)
    kernel=np.ones((POOL,POOL),'u1')
    peak=cv2.dilate(raw,kernel,anchor=(0,0))[::POOL,::POOL]
    return np.concatenate((mean,peak[:,:,:1],peak[:,:,3:]),axis=-1)


def route_queries(data,pose):
    from native_raster import sampling
    # The core proposal points are pulled back to available observation(s) by odometry.
    ids=[]
    plan=sampling(data,pose)
    for lag,(src,p,empty) in enumerate(plan):
        cells=np.floor((p[:,:,0]-ORIGIN)/PITCH).astype('i4')
        use=((cells>=0)&(cells<SHAPE)).all(2)
        if lag:
            use &= ~empty[:,None]
        idx=(src[:,None]*SHAPE[0]+cells[:,:,0])*SHAPE[1]+cells[:,:,1]
        ids.append(np.where(use,idx,-1))
    return np.stack(ids,-1).astype('i4')
