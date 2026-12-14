"""Rolling metric map, purely causal. Public geometry uses ego metres (x forward, y right).
The writer accepts only independent sensor observations. Never refresh from its own predictions.
"""
from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np
from scipy.optimize import linear_sum_assignment

# Shorter retention for clipped paint segments than for point landmarks.
LINE={'center_line','edge_line','lane_divider'}
TTL={'traffic_control_signal':1.6,'crosswalk':1.2,'direction_arrow':.9,'stop_slow_marking':.9,'stop_line':.8}
def lifetime(k):return TTL.get(k,.5)

@dataclass
class LocalMap:
    elements: list=field(default_factory=list)
    lanes: list=field(default_factory=list)
    successors: list=field(default_factory=list)
    time_s: float=0.
    adjustment_m: tuple=(0.,0.)
    def graph(self):return dict(lanes=self.lanes,successors=self.successors,units='m',coordinate_frame='ego')

def vertices(v):
    return np.asarray(v['points'][:-1] if v['geometry']=='Polygon' else v['points'],np.float32)

def with_points(v,p):
    pts=p.tolist()
    if v['geometry']=='Polygon':pts.append(pts[0])
    return dict(v,points=pts)

@lru_cache(None)
def orders(n,poly):
    a=np.arange(n)
    if n==1:return a[None]
    return np.stack([np.roll(z,i) for z in (a,a[::-1]) for i in range(n if poly else 1)])

def costs(a,b,poly=False):
    # a = observations, b = map. Returns best permutation into a's vertex order.
    order=orders(a.shape[1],poly)
    d=np.linalg.norm(a[:,None,None]-b[None,:,order,:],axis=-1).mean(-1)
    return d.min(-1),order[d.argmin(-1)]

def match(d,limit):
    if not d.size:return []
    i,j=linear_sum_assignment(np.where(d<=limit,d,1000.))
    return [(int(x),int(y)) for x,y in zip(i,j) if d[x,y]<=limit]

def inside(center):
    return -8.<=center[0]<28. and -16.<=center[1]<16.

def group(items):
    out={}
    for i,v in enumerate(items):out.setdefault(v['kind'],[]).append(i)
    return out

def associate(current,prior):
    groups=group(prior)
    result={}
    for kind,ids in group(current).items():
        js=groups.get(kind,[])
        if not js:continue
        p=np.stack([vertices(current[i]) for i in ids])
        q=np.stack([vertices(prior[i]) for i in js])
        d,order=costs(p,q,current[ids[0]]['geometry']=='Polygon')
        for i,j in match(d,1.02 if kind in LINE else 1.32):
            result[ids[i]]=(js[j],q[j][order[i,j]],float(d[i,j]))
    return result

def lane_pairs(current,prior):
    if not current or not prior:return {}
    a=np.array([v['center'] for v in current])
    b=np.array([v['center'] for v in prior])
    d=np.linalg.norm(a[:,None]-b[None],axis=-1).mean(-1)
    return dict(match(d,1.2))

def moved_lanes(lanes,xy,dt,retention=None):
    result=[]
    for lane in lanes:
        age=lane['age']+dt
        center=xy(lane['center'])
        if age>(retention(lane,center) if retention is not None else .45)+1.e-7:continue
        if inside(center.mean(0)):
            result.append(dict(lane,center=center.tolist(),age=age,left=xy(lane['left']).tolist(),
                               right=xy(lane['right']).tolist()))
    return result

def links_for(links,lanes):
    ids={v['id'] for v in lanes}
    return [dict(e) for e in links if e['from'] in ids and e['to'] in ids]

def fuse_lanes(graph,prior):
    """Use registered geometry and topology but never introduce an unsupported successor."""
    lanes=graph['lanes']
    pairs=lane_pairs(lanes,prior.lanes)
    ids={lanes[i]['id']:prior.lanes[j]['id'] for i,j in pairs.items()}
    known={(e['from'],e['to']) for e in prior.successors}
    agreed=set()
    for e in graph['successors']:
        if (ids.get(e['from']),ids.get(e['to'])) in known:agreed.update((e['from'],e['to']))
    out=[]
    for i,lane in enumerate(lanes):
        v=dict(lane)
        if i in pairs:
            prev=prior.lanes[pairs[i]]
            weight=(.38 if v['id'] in agreed else .24)*np.exp(-prev['age']*2)
            for name in ('center','left','right'):
                v[name]=((1-weight)*np.asarray(lane[name])+weight*np.asarray(prev[name])).tolist()
        out.append(v)
    return dict(graph,lanes=out),pairs

class MapMemory:
    fusion=staticmethod(fuse_lanes)
    def __init__(self,cuts):
        self.cuts=cuts
        self.reset()
    def reset(self):
        self.state=LocalMap()
        self.serial=0
    def new_id(self):
        self.serial+=1
        return self.serial
    def read(self,step,*,retention=None):
        dt,dx,dy,yaw=map(float,step)
        if not np.isfinite(step).all() or dt<=0 or dt>.35 or abs(yaw)>.6 or np.hypot(dx,dy)>4:
            self.reset()
            return LocalMap()
        c,s=np.cos(yaw),np.sin(yaw)
        rot=np.array([[c,-s],[s,c]],np.float32)
        shift=np.array([dx,dy],np.float32)
        def xy(points):return (np.asarray(points,np.float32)-shift)@rot
        elements=[]
        for v in self.state.elements:
            age=v['age']+dt
            if age>lifetime(v['kind']):continue
            coords=xy(vertices(v))
            if inside(coords.mean(0)):
                elements.append(dict(with_points(v,coords),age=age,sigma=v['sigma']+.12*dt,
                                     source='memory'))
        lanes=moved_lanes(self.state.lanes,xy,dt,retention)
        return LocalMap(elements,lanes,links_for(self.state.successors,lanes),self.state.time_s+dt)
    def update(self,prior,observations,graph):
        if any(v.get('source','sensor')!='sensor' for v in observations):
            raise ValueError('History is not an independent measurement')
        # Lower-confidence proposals may be read by the model but cannot maintain a track.
        fresh=[v for v in observations if v['score']>=max(.64,self.cuts[v['kind']]-.11)
               and inside(vertices(v).mean(0))]
        association=associate(fresh,prior.elements)
        # Small robust translation only. Reject isolated and spatially concentrated evidence.
        deltas=[];centers=[]
        for i,(j,old,err) in association.items():
            if err<.62 and fresh[i]['score']>=self.cuts[fresh[i]['kind']]:
                center=vertices(fresh[i]).mean(0)
                centers.append(center)
                deltas.append(center-old.mean(0))
        drift=np.zeros(2,np.float32)
        if len(deltas)>=3 and np.ptp(centers,axis=0).max()>4:
            median=np.median(deltas,axis=0)
            if np.median(np.linalg.norm(deltas-median,axis=-1))<.28:
                drift=np.clip(.38*median,-.12,.12)
        elements=[]; matched=set()
        for i,m in enumerate(fresh):
            pts=vertices(m)
            if i in association:
                j,old,d=association[i]
                prev=prior.elements[j]
                matched.add(j)
                weight=min(.6,.26+.09*prev['support'])*np.exp(-prev['age']*1.4)
                pts=(1-weight)*pts+weight*(old+drift)
                uid=prev['id'];support=prev['support']+1
                score=.6*m['score']+.4*prev['score']
                sigma=.65*prev['sigma']+.35*d
            else:
                uid=self.new_id();support=1;score=m['score'];sigma=.32
            if not inside(pts.mean(0)):continue
            item=with_points(m,pts)
            item.pop('cell',None)
            elements.append(dict(item,id=uid,age=0.,last_seen=prior.time_s,support=support,score=score,
                                 sigma=float(sigma),source='sensor'))
        for j,v in enumerate(prior.elements):
            if j in matched:continue
            pts=vertices(v)+drift
            if inside(pts.mean(0)):elements.append(with_points(v,pts))
        elements.sort(key=lambda v:v['score']-.26*v['age'],reverse=True)
        smoothed,pairs=self.fusion(graph,prior)
        ids={};lanes=[]
        for i,lane in enumerate(smoothed['lanes']):
            if not inside(np.mean(lane['center'],axis=0)):continue
            prev=prior.lanes[pairs[i]] if i in pairs else None
            uid=prev['id'] if prev else self.new_id()
            ids[lane['id']]=uid
            lanes.append(dict(lane,id=uid,age=0.,support=prev['support']+1 if prev else 1))
        seen=set(ids.values())
        lanes.extend(v for v in prior.lanes if v['id'] not in seen)
        lanes=lanes[:72]
        links=[dict(e,**{'from':ids[e['from']],'to':ids[e['to']]}) for e in graph['successors']
               if e['from'] in ids and e['to'] in ids]
        links.extend(e for e in prior.successors if e['from'] not in seen or e['to'] not in seen)
        self.state=LocalMap(elements[:128],lanes,links_for(links,lanes),prior.time_s,tuple(map(float,drift)))
        return self.state
