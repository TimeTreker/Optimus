"""Optional one-scan bridge for V1.11. No map labels, prior predictions, or future events are stored."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter
from acs_native_stream import relative
from acs_v110_evidence import current_scan
from acs_native import rotxy
import torch


def previous_support(points,pose):
    # Unnormalize actual sensor inputs, y is left-positive in native().
    xyz=points[:,:3].detach().cpu().numpy()*[60.,20.,3.]
    xy=xyz[:,:2]
    if len(xy)<10:return np.empty(0,dtype=int)
    tree=cKDTree(xy)
    # No model-occupancy feedback. A local lower quantile gives supporting
    # ground. Reject isolated returns and very tall/overhanging structures.
    z=xyz[:,2]
    pairs=tree.sparse_distance_matrix(tree,2.4,output_type='coo_matrix')
    ok=pairs.data>=.65
    ri,ci=pairs.row[ok],pairs.col[ok]
    counts=np.bincount(ri,minlength=len(xy))
    valid=np.flatnonzero(counts>=8)
    if not len(valid):return np.empty(0,dtype=int)
    order=np.lexsort((z[ci],ri))
    offsets=np.cumsum(counts)-counts
    idx=offsets[valid]+np.floor(.20*(counts[valid]-1)).astype(int)
    h=z[valid]-z[ci[order[idx]]]
    sel=valid[(h>=.30)&(h<=2.9)]
    if not len(sel):return np.empty(0,dtype=int)
    neighbours=cKDTree(xy[sel]).query_ball_point(xy[sel],.65,return_length=True)
    sel=sel[neighbours>=2]
    uv=rotxy(torch.from_numpy(xy[sel]),pose).numpy()
    bins=np.floor((uv+20)/.4).astype(int)
    bins=bins[((bins>=0)&(bins<[200,100])).all(1)]
    return np.unique(bins[:,0]*100+bins[:,1])


class Bridge:
    def __init__(self):
        self.last=None

    def update(self,f,current,road,states):
        if f.reset:self.last=None
        e=current_scan(f)
        if e is not None:
            if current is None:raise ValueError('delivered scan missing')
            self.last=(f.index,f.frame,e.cap,e.pose,current.detach().cpu().clone())
            return states.copy(),None
        prev,self.last=self.last,None
        if prev is None:return states.copy(),None
        idx,frame,cap,pose,points=prev
        # At most one consecutive read. Deadline includes 75 ms of sensor latency.
        if idx+1!=f.index or not 0<f.cap-cap<=150000 or not 0<f.deadline-cap<=225000:
            return states.copy(),None
        support=previous_support(points,relative(f.pose,pose))
        zone=maximum_filter(road.reshape(200,100).astype('u1'),size=3,mode='constant').ravel()
        added=support[(zone[support]>0)&(states[support]!=2)]
        pred=states.copy()
        pred[added]=2
        return pred,dict(source=frame,age_us=int(f.deadline-cap),added=added.tolist())
