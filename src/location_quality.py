"""Topology diagnostics fitted without using any validation drive from the 43-clip evaluation."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial import cKDTree
from topology_location import unit, rot


def descriptors(q, edges):
    length = np.linalg.norm(np.diff(q,axis=1),axis=2).sum(1)
    bend = np.linalg.norm(unit(q[:,3]-q[:,0])-unit(q[:,-1]-q[:,-4]),axis=1)
    a,b = edges.T
    gap = np.linalg.norm(q[a,-1]-q[b,0],axis=1)
    angle = np.linalg.norm(unit(q[a,-1]-q[a,-4])-unit(q[b,3]-q[b,0]),axis=1)
    p = np.linalg.norm(q, axis=2)
    lane = np.column_stack((length/20, np.log1p(length),bend,p.mean(1)/20,
                            np.abs(q[:,:,1]).mean(1)/10))
    edge = np.column_stack((np.log1p(gap),gap<1,angle,angle**2,
                            np.minimum(length[a],length[b])/10,
                            np.maximum(length[a],length[b])/20,
                            (bend[a]+bend[b])/2,p[a,-1]/20))
    return lane,edge


def fit_logistic(x,y):
    def loss(b):
        a = x@b
        return np.logaddexp(0,a).sum()-a@y+.3*b@b, x.T@(expit(a)-y)+.6*b
    result = minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def collect(records):
    results = []
    for r in records:
        idx = int(r['tag'].split('-')[1])
        with np.load(f'/quality/{idx}.npz') as z:
            q = z['q'].astype(float)
            p = z['pairs']
            p = p[p[:,2]>0]
            residual = np.linalg.norm(z['goal'],axis=2).mean(1)
            ok = (z['label']>=0) & (residual<=1.)
            y = (p[:,4]>0) & ok[p[:,0]] & ok[p[:,1]]
            lanes,edges = descriptors(q,p[:,:2])
            matched = z['label']>=0
            results.append((lanes[matched],residual[matched],edges,y.astype(float)))
    return [np.concatenate(v) for v in zip(*results)]


def train():
    root = Path('/runexp/fit')
    jobs = json.loads((root/'split.json').read_bytes())
    split = json.loads(Path('/origsplit.json').read_bytes())
    for r in jobs['train']+jobs['cal']:
        i = int(r['tag'].split('-')[1])
        assert split['routes'][i]['split']==1 and split['routes'][i]['route']==r['route']
    lx,ly,x,y = collect(jobs['train'])
    lv,le,u,v = collect(jobs['cal'])
    print('train',len(lx),len(y),int(y.sum()),'cal',len(lv),len(v),int(v.sum()))
    def bias(z):
        return np.column_stack((z,np.ones(len(z))))
    # Estimate conditional RMS centerline error, not absolute confidence in existence.
    sigma = np.linalg.lstsq(bias(lx),ly**2,rcond=None)[0]
    model = fit_logistic(bias(x),y)
    logits = bias(u) @ model
    platt = fit_logistic(bias(logits),v)
    uncal = float(np.mean((expit(logits)-v)**2))
    calibrated = float(np.mean((expit(bias(logits)@platt)-v)**2))
    report = dict(train_edges=len(y),cal_edges=len(v),brier_raw=uncal,brier_calibrated=calibrated,
                  lane_count=len(lx),matched_rmse=float(np.sqrt(np.mean(le**2))))
    print(report)
    np.savez(root/'quality.npz',lane=sigma,edge=model,platt=platt)
    (root/'quality.json').write_text(json.dumps(report))


class Quality:
    def __init__(self, path):
        with np.load(path) as z:
            self.lane,self.edge,self.platt = (z[key] for key in ('lane','edge','platt'))
        self.past = []

    def observe(self, q, edges, grid, local, t, frame, mission):
        # Per-point camera projection and LiDAR support are visibility proxies.
        # A projected ray behind a nearer above-ground return is not marked clear.
        lane,edge = descriptors(q,edges)
        sigma = np.sqrt(np.clip(lane@self.lane[:-1]+self.lane[-1],.04,2.4))
        logits = edge@self.edge[:-1]+self.edge[-1]
        confidence = expit(logits*self.platt[0]+self.platt[1])
        xy = q.reshape(-1,2)
        rays = xy[:,None]*np.linspace(.12,.92,10)[None,:,None]
        ij = np.floor(rays+32).astype(int)
        ii = np.floor(xy+32).astype(int)
        def sample(idx):
            x,y = idx[...,0],idx[...,1]
            good = (x>=0)&(x<len(grid))&(y>=0)&(y<grid.shape[1])
            return grid[x.clip(0,len(grid)-1),y.clip(0,grid.shape[1]-1)]*good[...,None]
        projected = sample(ii)
        blocked = (sample(ij)[...,5]>0).any(1)
        visible = ((projected[:,2]>100)&~blocked)|(projected[:,4]>0)
        mask = visible.reshape(-1,12)
        # Compare with distinct already-published observations in the odometry frame.
        self.past = [(at,tree) for at,tree in self.past if 0<t-at<.61]
        yaw = rot(local[2]).T
        points = xy@yaw + local[:2]
        directions = unit(np.gradient(q,axis=1)).reshape(-1,2)@yaw
        vectors = np.c_[points,2.*directions]
        counts = np.zeros(len(points),int)
        for at,tree in self.past:
            counts += tree.query(vectors,distance_upper_bound=1.4)[0] < 1.4
        if visible.any():
            self.past.append((t,cKDTree(vectors[visible])))
        counts = counts.reshape(-1,12)
        return dict(frame=frame, time=t, mission=mission, source='direct', model='e46cdb44',
                    sigma_m=sigma.round(3).tolist(), visible_bits=(mask@2**np.arange(12)).tolist(),
                    history=counts.tolist(), raw=expit(logits).round(5).tolist(),
                    calibrated=confidence.round(5).tolist())


if __name__=='__main__':
    train()
