"""Short-range, sensor-only vector tracks in ego metres. SD hints never enter this filter."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from local_map_memory import MapMemory,links_for,fuse_lanes
from sd_local_map import RoadMap
from topology_memory import TopologyMemory,MAX_AGE,crop_lane,crop_history,hidden

def samples(lanes):
    return np.asarray([l['center'] for l in lanes],float).reshape(-1,12,2)
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-6)
def margins(l):
    p=np.array([l['center'][0],l['center'][-1]])
    return np.minimum(p-[-8.,-16.],[28.,16.]-p).min(-1)
def associate(lanes,old):
    """Gate by orientation and absolute distance before bipartite assignment."""
    if not lanes or not old:return {}
    p=samples(lanes);q=samples(old)
    first=unit(p[:,-1]-p[:,0]);last=unit(q[:,-1]-q[:,0])
    direction=first@last.T
    norm=np.linalg.norm(p[:,None]-q[None],axis=-1)
    d=norm.mean(-1)
    # Penalise mismatches at forks. A similar midpoint alone is insufficient.
    end=norm[:,:,[0,-1]].max(-1)
    good=(d<=1.55)&(direction>.75)&(end<=3.4)
    cost=d+.12*end+.9*(1-direction)+.24*np.array([l['age'] for l in old])
    rows,cols=linear_sum_assignment(np.where(good,cost,1000.))
    return {int(i):int(j) for i,j in zip(rows,cols) if good[i,j]}

def residual_fusion(graph,prior,*,stable=False):
    obs=graph['lanes']
    # Reclip a copy for association, preserve the true endpoints in storage.
    previous=[];indices=[]
    if stable:
        baseline,matches=fuse_lanes(graph,prior)
        previous=prior.lanes;indices=list(range(len(previous)))
    else:
        for j,v in enumerate(prior.lanes):
            part=crop_lane(v)
            if part is not None:
                previous.append(part);indices.append(j)
        matches=associate(obs,previous)
    old_ids={i:previous[j]['id'] for i,j in matches.items()}
    seen={(e['from'],e['to']) for e in prior.successors}
    prev_id={v['id']:old_ids[i] for i,v in enumerate(obs) if i in old_ids}
    verified=set()
    for e in graph['successors']:
        if (prev_id.get(e['from']),prev_id.get(e['to'])) in seen:
            verified.update((e['from'],e['to']))
    out=[]
    for i,v in enumerate(obs):
        score=float(v['confidence'])
        sigma=.22+.62*(1.-score)
        lane=dict(v,sigma_m=sigma,agreement=0,observation_score=score)
        if i in matches:
            old=previous[matches[i]]
            a=np.array(v['center']);b=np.array(old['center'])
            tangent=unit(np.gradient(a,axis=0))
            delta=b-a
            along=np.sum(delta*tangent,axis=1,keepdims=True)*tangent
            normal=delta-along
            # Let new endpoints move with the field of view. Limit previous
            # geometry's leverage at points that disagree with today's measurement.
            diff=np.linalg.norm(normal,axis=-1)
            innovation=float(np.sqrt(np.mean(diff**2)))
            age=old['age']
            variance=old['sigma_m']**2+.12*age
            weight=np.clip(sigma**2/(variance+sigma**2),.12,.62)*np.exp(-age/.55)
            connected=v['id'] in verified
            weight*=1. if connected else .82
            if stable:
                weight=(.38 if connected else .24)*np.exp(-2*age)
                for key in ('center','left','right'):lane[key]=baseline['lanes'][i][key]
            else:
                shift=weight*np.minimum(1.,.55/(diff+.001))[:,None]*(normal+.35*along)
                for key in ('center','left','right'):
                    lane[key]=np.clip(np.asarray(v[key])+shift,[-8.,-16.],[28.,16.]).tolist()
            lane.update(confidence=.62*score+.38*old['confidence'],
                sigma_m=float(np.sqrt((1.-weight)**2*sigma**2+weight**2*variance+.24*innovation**2)),
                agreement=(old['agreement']+1 if connected else max(0,old['agreement']-1)))
        lane['edge_margin_m']=margins(lane).tolist()
        lane['unconfirmed_s']=0.
        out.append(lane)
    return dict(graph,lanes=out),{i:indices[j] for i,j in matches.items()}

class VectorTracks(MapMemory):
    fusion=staticmethod(residual_fusion)

def reliability(l):
    return (.54*l['confidence']+.25+.018*min(l['support']-1,6)+.025*min(l['agreement'],4)
            -.5*max(0,l['sigma_m']-.25))

def consolidate(lanes):
    """Only suppress redundant historical tracks, never collapse different fork endpoints."""
    if len(lanes)<2:return lanes
    p=samples(lanes)
    rank=sorted(range(len(p)),key=lambda i:(lanes[i]['age']>0,-lanes[i]['confidence']))
    keep=[]
    for i in rank:
        if lanes[i]['age'] and keep:
            d=np.linalg.norm(p[keep]-p[i],axis=-1)
            if ((d.mean(-1)<.8)&(d.max(-1)<1.4)).any():continue
        keep.append(i)
    return [lanes[i] for i in sorted(keep)]

class VectorMemory(TopologyMemory):
    def __init__(self,cuts,*,gate=.51,stable=True):
        super().__init__(cuts)
        self.tracks=VectorTracks(cuts)
        self.stable=stable
        if stable:self.tracks.fusion=lambda g,p:residual_fusion(g,p,stable=True)
        self.gate=gate

    def lifetime(self,lane,center,mask):
        if not hidden(center,mask):return .45
        if lane['support']<2:return .45
        # Missing support in previously visible areas is a weak negative. A
        # known occlusion can never accumulate such negative evidence.
        quality=reliability(lane)-min(.55,2.*lane['unconfirmed_s'])
        if quality<self.gate:return .45
        return MAX_AGE

    def update(self,prior,direct,graph):
        visibility_mask=self.mask
        local=super().update(prior,direct,graph)
        for lane in local.lanes:
            if lane['age']>0 and not hidden(lane['center'],visibility_mask):
                lane['unconfirmed_s']+=float(self.step[0])
        return RoadMap(local.elements,self.topology['lanes'],self.topology['successors'],
                       local.time_s,local.adjustment_m,local.roads)

    def layer(self,local):
        lanes=[];partial=[]
        for l in local.lanes:
            t=l['age']
            if t>0 and l['support']<2:continue
            sigma=float(np.hypot(l['sigma_m'],.24*t))
            w=np.exp(-t/1.1-.6*max(0,sigma-.3))
            lane=dict(l,source='history' if t else 'sensor',confidence=float(l['confidence']*w),sigma_m=sigma)
            if t>.45:
                # An endpoint cropped by the previous FOV is no longer a reliable
                # junction when the FOV expands. Preserve observed fragments separately.
                initial=np.asarray(l['edge_margin_m'])
                if np.any((initial<1.4)&(margins(l)-initial>1.8)):
                    part=crop_lane(lane)
                    if part is not None:partial.append(dict(part,source='fragment'))
                    continue
            lanes.append(lane)
        g=crop_history(dict(lanes=lanes,successors=local.successors,coordinate_frame='ego',units='m'))
        selected=consolidate(g['lanes']) if not self.stable or self.mask.any() else g['lanes']
        links=links_for(g['successors'],selected)
        by_id={v['id']:v for v in selected}
        for link in links:
            a,z=by_id[link['from']],by_id[link['to']]
            age=max(a['age'],z['age'])
            link.update(age=age,source='history' if age else 'sensor',
                        confidence=min(a['confidence'],z['confidence'],float(link['confidence']*np.exp(-age/1.1))))
        return dict(g,lanes=selected,successors=links,fragments=partial)
