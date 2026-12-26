"""Measured clusters only. Transform both history scans into the read pose
before estimating velocities. Never keep a prediction as a sensor point."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from acs_v112 import delivered,detect,geometry,promote,relative,current_scan


def warp(points,pose):
    x,y,a=pose
    c,s=np.cos(a),np.sin(a)
    return points@np.array([[c,s],[-s,c]])+[x,y]


def bins(xy):
    i=np.floor((xy+20.)/.4).astype(int)
    i=i[((i>=0)&(i<[200,100])).all(1)]
    return i[:,0]*100+i[:,1]


def components(xyz,ids):
    if not len(ids):return []
    # A positive cell may also contain road returns. Propagating those points
    # smears the footprint after an ego rotation or object translation.
    keys=bins(xyz[:,:2])
    top=np.full(20000,-np.inf)
    np.maximum.at(top,keys,xyz[:,2])
    pts=xyz[np.isin(keys,ids)&(xyz[:,2]>=top[keys]-.12),:2]
    if len(pts)<2:return []
    tree=cKDTree(pts)
    graph=tree.sparse_distance_matrix(tree,.72,output_type='coo_matrix')
    n,assignment=connected_components(graph,directed=False)
    return [pts[assignment==i] for i in range(n) if np.sum(assignment==i)>=2]


def associate(a,b,dt):
    # Reciprocal match. Require comparable shape, size and no close second choice.
    if not a or not b:return {}
    mean=lambda sets:np.array([p.mean(0) for p in sets])
    before,after=mean(a),mean(b)
    d=np.linalg.norm(before[:,None]-after[None],axis=2)
    out={}
    for j,i in enumerate(d.argmin(0)):
        if d[i].argmin()!=j or d[i,j]>dt*15+.15:continue
        if len(a)>1 and np.partition(d[:,j],1)[1]-d[i,j]<.22:continue
        if len(b)>1 and np.partition(d[i],1)[1]-d[i,j]<.22:continue
        if max(len(a[i]),len(b[j]))>3*min(len(a[i]),len(b[j])):continue
        if np.linalg.norm(np.ptp(a[i],axis=0)-np.ptp(b[j],axis=0))>.65:continue
        out[j]=(int(i),(after[j]-before[i])/dt)
    return out


class Motion:
    def __init__(self,net):
        self.scans=[]
        self.net=net

    def update(self,f,points,road,state):
        if f.reset:self.scans.clear()
        if self.scans:
            idx,_,cap,_,_=self.scans[-1]
            if idx+1!=f.index or not 0<f.cap-cap<=150000:self.scans.clear()
        event=current_scan(f)
        if event is not None:
            xyz=delivered(f,points)
            ids=detect(self.net,xyz)
            current,added=promote(state,ids,road)
            self.scans.append((f.index,f.frame,f.cap,f.pose,components(xyz,ids)))
            self.scans=self.scans[-3:]
            return current,current.copy(),current.copy(),dict(now=added.tolist())
        history,self.scans=self.scans,[]
        empty=(state.copy(),state.copy(),state.copy(),{})
        if not history or f.deadline-history[-1][2]>225000:return empty
        groups=[[warp(p,relative(f.pose,pose)) for p in sets] for _,_,_,pose,sets in history]
        links=[associate(a,b,(history[j+1][2]-history[j][2])*1.e-6)
               for j,(a,b) in enumerate(zip(groups,groups[1:]))]
        static=[]
        moved=[]
        tracks=[]
        for j,pts in enumerate(groups[-1]):
            shifted=pts
            # Single-scan propagation is evaluated separately, never assumed
            # to be a current hit. Motion needs two consistent displacements.
            if len(links)==2 and j in links[-1]:
                i,v=links[-1][j]
                if i in links[0]:
                    _,u=links[0][i]
                    speed=np.linalg.norm(.5*(u+v))
                    if (1.6<=speed<=15 and np.linalg.norm(u-v)<=max(1.25,.35*speed)
                            and min(len(pts),len(groups[-2][i]))>=3 and np.ptp(pts,axis=0).max()<5.):
                        # Targets are endpoints at capture, expressed in the read pose.
                        delta=.5*(u+v)*((f.cap-history[-1][2])*1.e-6)
                        shifted=pts+delta
                        tracks.append(dict(speed=round(float(speed),3),xy=pts.mean(0).tolist(),
                                           offset=delta.tolist(),points=len(pts)))
            static.extend(bins(pts))
            moved.extend(bins(shifted))
        read=lambda support:promote(state,np.unique(np.asarray(support,dtype=int)),road)
        a,sa=read(static)
        b,sb=read(moved)
        return state.copy(),a,b,dict(source=history[-1][1],age_us=int(f.deadline-history[-1][2]),
             depth=len(history),tracks=tracks,static=sa.tolist(),moved=sb.tolist())
