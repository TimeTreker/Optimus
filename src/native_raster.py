"""Independent camera/lidar BEV rasterization. No labels, map, or future inputs."""
import numpy as np
import torch
from bev_policy import CAMERAS, X_RANGE, Y_RANGE, camera_projection
from metis_map_v7 import odometry
from metis_map_v4 import axes

SIZES=(128,256)
LOW=np.array([X_RANGE[0],Y_RANGE[0]],'f4')
SPAN=np.array([X_RANGE[1],Y_RANGE[1]],'f4')-LOW
CROSS=np.array([(i,j) for i in (-1,0,1) for j in (-1,0,1)],'i4')


class Raster:
    def __init__(self,rig,size):
        assert size in SIZES
        self.size=size
        self.mount=np.array(rig['lidar']['mount']['xyz_m'],'f4')
        assert not any(rig['lidar']['mount'][k] for k in ('yaw_deg','pitch_deg'))
        # In the overlap use the camera closest to the optical axis.
        grid,mask=camera_projection(rig,size,0.)
        view=(grid.square().sum(-1)+(1-mask)*100.).argmin(0)
        a,b=torch.arange(size)[:,None],torch.arange(size)[None,:]
        uv=grid[view,a,b]
        self.w,self.h=wh=[int(rig['front']['attributes']['image_size_'+k]) for k in 'xy']
        for name in CAMERAS:
            assert [int(rig[name]['attributes']['image_size_'+k]) for k in 'xy']==wh
        u,v=np.floor((uv.numpy()+1)*np.array(wh)*.5).astype('i4').T.swapaxes(1,2)
        self.mask=mask.any(0).numpy()
        self.pixel=np.where(self.mask,(view.numpy()*self.h+v)*self.w+u,0).astype('i4')
        assert self.pixel.min()>=0 and self.pixel.max()<len(CAMERAS)*self.w*self.h

    def __call__(self,bgr,points):
        n=self.size
        assert bgr.shape==(4,self.h,self.w,3)
        pixels=bgr.reshape(-1,3)[self.pixel]
        out=np.zeros((n,n,6),'u1')
        # Intensity, yellow/blue contrast and projection support. A valid projection
        # does not imply observed road; the model can use elevated returns to reject it.
        out[:,:,0]=pixels[:,:,1]
        out[:,:,1]=((pixels[:,:,2].astype('i2')-pixels[:,:,0]+255)//2)
        out[:,:,2]=255
        out[~self.mask]=0
        xyz=points[:,:3]+self.mount
        ix=np.floor((xyz[:,:2]-LOW)*(n/SPAN)).astype('i4')
        valid=((ix>=0)&(ix<n)).all(1)
        a,b=ix[valid].T
        z=(xyz[valid,2]>.25).astype('i4')
        out[a,b,3+z]=255
        np.maximum.at(out[:,:,5],(a,b),np.rint(points[valid,3].clip(0,1)*255).astype('u1'))
        return out


def sampling(data,pose):
    cut,at,anchor=data['counts'].T
    assert np.all((anchor>=0)&(anchor<=at)) and np.all(np.diff(pose[:,0])>0)
    # No intact-stream frame during dropout. Recovery always starts cold.
    start=np.where((cut>0)&(at>=cut+20),cut+20,0)
    assert np.all((cut<=0)|(at>=cut+20)|(anchor==cut-1))
    prev=np.maximum(start,anchor-4)
    assert np.all((prev<=anchor)&(prev>=start))
    prev=np.where(pose[anchor,0]-pose[prev,0]<.61,prev,anchor)
    node=np.repeat(np.arange(len(at)),np.diff(data['offsets']))
    q=data['q']
    normal=axes(q)[:,:,1]
    sites=q[:,:,None,:]+normal[:,None,None,:]*np.array([0.,-1.7,1.7],'f4')[:,None]
    result=[]
    for src in (anchor,prev):
        tr,rot=odometry(pose[src],pose[at])
        # Pull each query back to its last valid sensor frame.
        points=(sites.reshape(len(q),-1,2)@rot[node].transpose(0,2,1)+tr[node,None]).reshape(sites.shape)
        result.append((src[node],points,((src==anchor)&(prev==anchor))[node]))
    return result


def gather(rasters,plan,n):
    # Gather input patches before training the shared 3x3 kernel. This is exactly
    # zero-padded dense cross-correlation at the requested grid indices.
    out=np.empty((len(plan[0][0]),12,3,2,9,6),'u1')
    for t,(src,points,missing) in enumerate(plan):
        ij=np.floor((points-LOW)*(n/SPAN)).astype('i4')
        valid=((ij>=0)&(ij<n)).all(-1)
        if t:
            valid &= ~missing[:,None,None]
        a=ij[...,0,None]+CROSS[:,0]
        b=ij[...,1,None]+CROSS[:,1]
        cell=(src[:,None,None,None]*n+a)*n+b
        ok=(a>=0)&(b>=0)&(a<n)&(b<n)&valid[...,None]
        cell[~ok]=0
        out[:,:,:,t]=rasters.reshape(-1,6)[cell]
        out[:,:,:,t][~ok]=0
    return out


def context(bev,plan):
    # Frozen DINOv3 + learned camera-to-BEV + lidar context at each proposal point.
    src,points,_=plan[0]
    ij=np.floor((points[:,:,0]-LOW)*(32/SPAN)).astype('i4')
    ok=((ij>=0)&(ij<32)).all(-1)
    a,b=ij.clip(0,31).transpose(2,0,1)
    v=bev.transpose(0,2,3,1)[src[:,None],a,b]
    v[~ok]=0.
    return v.astype('f2')
