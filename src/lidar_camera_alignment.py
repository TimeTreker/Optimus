"""Causal, pre-fusion camera yaw alignment from raw LiDAR silhouettes. No map or rig lookup."""
from collections import deque
import math

import cv2
import numpy as np


def silhouettes(cloud,mount):
    # Inspect adjacent beams on the same ring, including the wrap at +/- pi.
    xyz=np.asarray(cloud[:,:3],dtype=np.float32)
    if not len(xyz):
        return np.empty((0,3),'f4')
    r=np.linalg.norm(xyz,axis=1)
    az=np.arctan2(xyz[:,1],xyz[:,0])
    pitch=np.degrees(np.arcsin((xyz[:,2]/np.maximum(r,.01)).clip(-1,1)))
    optics=mount['attributes']
    low,high=float(optics['lower_fov']),float(optics['upper_fov'])
    rings=np.rint((pitch-low)*(int(optics['channels'])-1)/(high-low)).astype('i4')
    sweep=360.*float(optics['rotation_frequency'])*int(optics['channels'])/float(optics['points_per_second'])
    step=math.radians(sweep)
    order=np.lexsort((az,rings))
    a=np.concatenate([order,order[np.r_[True,np.diff(rings[order])!=0]]])
    # Form pairs by ring without bridging missing channels.
    b=np.roll(order,-1)
    cutoff=np.flatnonzero(np.r_[np.diff(rings[order])!=0,True])
    b[cutoff]=a[len(order):]
    left=order
    gap=(az[b]-az[left])%(2*math.pi)
    ok=(gap>step*.45)&(gap<step*5.2)
    far=np.maximum(r[left],r[b])
    for_front=r[left]<=r[b]
    near=np.where(for_front,left,b)
    keep=ok&((far-r[near])>np.maximum(.8,r[near]*.09))
    # The foreground stops between two rays. Use half a beam interval, not
    # the midpoint of two 3-D endpoints on different depth layers.
    return_points=[]
    for sign,mask in ((1,keep&for_front),(-1,keep&~for_front)):
        idx=near[mask]
        ang=az[idx]+sign*.5*step
        radial=np.linalg.norm(xyz[idx,:2],axis=1)
        return_points.append(np.stack((np.cos(ang)*radial,np.sin(ang)*radial,xyz[idx,2]),-1))
    assert all(abs(float(mount['mount'].get(k,0)))<1e-6 for k in ('pitch_deg','roll_deg','yaw_deg'))
    p=np.concatenate(return_points)+np.array(mount['mount']['xyz_m'],'f4')
    return p[(p[:,2]>.12)&(np.linalg.norm(p[:,:2],axis=1)>3.)]


def project(points,camera,angles):
    m=camera['mount']
    a=camera['attributes']
    w,h=int(a['image_size_x']),int(a['image_size_y'])
    f=(w*.5)/math.tan(.5*math.radians(float(a['fov'])))
    dx,dy,dz=(points-np.array(m['xyz_m'],np.float32)).T
    pitch=math.radians(m['pitch_deg'])
    assert abs(float(m.get('roll_deg',0)))<1.e-6
    yaw=np.radians(np.asarray(angles,dtype=np.float32))[:,None]
    along=dx*np.cos(yaw)+dy*np.sin(yaw)
    right=dy*np.cos(yaw)-dx*np.sin(yaw)
    z=along*math.cos(pitch)+dz*math.sin(pitch)
    vertical=along*math.sin(pitch)-dz*math.cos(pitch)
    u=right*f/z.clip(.1)+float(a.get('principal_x_px',w*.5))-.5
    v=vertical*f/z.clip(.1)+float(a.get('principal_y_px',h*.5))-.5
    return u,v,z


def edge_response(bgr):
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    gx=np.abs(cv2.Sobel(gray,cv2.CV_32F,1,0))
    gy=np.abs(cv2.Sobel(gray,cv2.CV_32F,0,1))
    x=gx/(gx+.6*gy+32.)
    sharp=cv2.GaussianBlur(x,(5,5),1.)
    return sharp-.6*cv2.blur(sharp,(19,3))


class CameraYaw:
    # Candidate offsets are relative to the supplied extrinsic. The scoring function
    # has no access to the recorded reference yaw, map or learned scene outputs.
    delta=np.arange(-20,21,dtype='f4')/10

    def __init__(self):
        self.history=deque(maxlen=48)
        self.last=None

    def observe(self,points,response,camera,coarse):
        h,w=response.shape
        u,v,z=project(points,camera,coarse+self.delta)
        ok=((z>1.)&(u>=2)&(u<w-3)&(v>=2)&(v<h-3)).all(0)
        count=int(ok.sum())
        if self.last is not None and abs(coarse-self.last)>.3:
            self.history.clear()
        self.last=coarse
        if count>=3:
            values=cv2.remap(response,u[:,ok].copy(),v[:,ok].copy(),cv2.INTER_LINEAR)
            # Avoid giving a single tall pole disproportionate influence.
            group=(u[len(u)//2,ok]//12).astype('i4')
            weight=1./np.sqrt(np.bincount(group)[group])
            profile=(values*weight).sum(1)/weight.sum()
            # Treat different parts of the image as independent checks. An isolated
            # high-contrast object must not be enough to recalibrate the full camera.
            buckets=(group//3)%3
            sectors=np.stack([((values*weight)[:,buckets==i]).sum(1) for i in range(3)])
            support=min(18.,weight.sum())
        else:
            profile=np.zeros(len(self.delta))
            support=0.
            sectors=np.zeros((3,len(self.delta)))
        self.history.append((profile,support,sectors))
        total=sum(n for _,n,_ in self.history)
        scores=sum(p*n for p,n,_ in self.history)/max(1.,total)
        peak=int(np.argmax(scores))
        zscore=float((scores[peak]-scores.mean())/(scores.std()+.001))
        gain=float(scores[peak]-scores[len(scores)//2])
        raw=float(self.delta[peak])
        levels=sum(s for _,_,s in self.history)
        # Stability against removing any one angular sector.
        peaks=self.delta[np.argmax(levels.sum(0)-levels,axis=1)]
        votes=int(np.sum((np.abs(peaks-raw)<=.6)&(peaks*raw>0)))
        enabled=(count>=3 and total>=64 and len(self.history)>=8 and votes>=2 and
                 .45<=abs(raw)<1.95 and zscore>1.32 and gain>.012)
        change=float(np.clip(.70*raw,-1.25,1.25)) if enabled else 0.
        return dict(n=count,weight=round(total,3),peak=round(raw,3),z=round(zscore,3),
                    gain=round(gain,5),votes=votes,delta=round(change,3))
