"""Current LiDAR and up to four independent older measurements in the ego frame."""
import numpy as np
from acs_v112 import current_scan,delivered,geometry,relative,XY,N,area_sum


class Returns:
    def __init__(self):
        self.scans=[]
        self.last=None

    def read(self,f,points):
        if f.reset or self.last is None or self.last[0]+1!=f.index or not 0<f.cap-self.last[1]<=150000:
            self.scans.clear()
        self.last=(f.index,f.cap)
        self.scans=[z for z in self.scans if 0<f.cap-z[0]<=450000]
        if current_scan(f) is None:
            return np.empty(0,dtype='i4'),np.zeros((0,24),dtype='f4')
        xyz=delivered(f,points)
        k,x,p=geometry(xyz)
        flat=(x[:,11]>0)&(abs(x[:,0])<=.12)&(x[:,1]<=.12)
        raised=(x[:,0]>=.16)|(x[:,1]>=.18)
        # Query one nearest physical cell per scan. Count independent captures, not returns.
        out=np.zeros((len(k),24),'f4')
        out[:,:12]=x
        out[:,12]=1
        out[:,13]=p
        # Additional sensor-only statistics in metres. No absolute pose, map or target.
        ids=np.floor((xyz[:,:2]+20.)/.4).astype(int)
        ok=((ids>=0)&(ids<[200,100])).all(1)
        idx=ids[ok,0]*100+ids[ok,1]
        lo=np.full(N,np.inf)
        np.minimum.at(lo,idx,xyz[ok,2])
        out[:,18]=np.clip(lo[k],-3,4)
        out[:,19]=np.linalg.norm(XY[k],axis=1)/40
        lower=np.isfinite(lo)
        support=np.zeros(N)
        support[k[flat]]=1
        for j,r in enumerate((3,7)):
            den=area_sum(lower.astype(float),r)[k]
            out[:,20+j*2]=area_sum(support,r)[k]/den.clip(1)
            out[:,21+j*2]=den/(r*r)
        for cap,pose,field in self.scans:
            dx,dy,yaw=relative(pose,f.pose)
            c,s=np.cos(yaw),np.sin(yaw)
            uv=np.floor((XY[k]@np.array([[c,s],[-s,c]])+[dx+20,dy+20])/.4).astype(int)
            ok=((uv>=0)&(uv<[200,100])).all(1)
            q=field[uv[ok,0]*100+uv[ok,1]]
            out[ok,14]+=(q>0)
            out[ok,15]+=(q==2)
            out[ok,16]+=(q==3)
            out[ok,17]+=(q==4)
        stamp=np.zeros(N,'u1')
        stamp[k]=1
        stamp[k[flat]]=2
        stamp[k[raised]]=3
        stamp[k[flat&(abs(x[:,0])<.05)&(x[:,3]<.06)]]=4
        out[:,15]+=out[:,17]
        self.scans.append((f.cap,tuple(f.pose),stamp))
        self.scans=self.scans[-4:]
        return k,out
