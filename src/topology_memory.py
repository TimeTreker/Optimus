"""Occlusion-aware sensor topology. Never use an occluded track to verify a new location."""
import numpy as np
from sd_local_map import SDMemory, RoadMap
from local_map_memory import links_for
from navigation_context import NavigationContext

MAX_AGE=1.5

def hidden(center,mask):
    xy=np.asarray(center)
    ij=np.floor((xy+[8,16])*[64/36,2]).astype(int)
    inside=((ij>=0)&(ij<64)).all(1)
    i,j=ij[inside].T
    return bool(len(i)>=3 and mask[i,j].mean()>=.6)

def visible_graph(graph,mask):
    lanes=[v for v in graph['lanes'] if not hidden(v['center'],mask)]
    return dict(graph,lanes=lanes,successors=links_for(graph['successors'],lanes))

def topology_layer(local):
    lanes=[]
    for lane in local.lanes:
        age=lane['age']
        if age>0 and lane['support']<2:continue
        lanes.append(dict(lane,source='history' if age>0 else 'sensor',
                          confidence=float(lane['confidence']*np.exp(-age/1.1))))
    links=links_for(local.successors,lanes)
    by_id={v['id']:v for v in lanes}
    for link in links:
        age=max(by_id[link['from']]['age'],by_id[link['to']]['age'])
        link.update(age=age,source='history' if age>0 else 'sensor',
                    confidence=float(link['confidence']*np.exp(-age/1.1)))
    return dict(lanes=lanes,successors=links,coordinate_frame='ego',units='m')

class TopologyMemory(SDMemory):
    """Compatible with RoadAwareTemporalBEV.step. Expose a distinct, non-measured graph layer."""
    def __init__(self,cuts,*,refine=True):
        super().__init__(cuts)
        self.refine=refine
        self.mask=None
        self.topology_prior=None
        self.topology=None
        self.context=NavigationContext()
        self.navigation_hint=self.context.view()

    def lifetime(self,lane,center,mask):
        stable=self.refine and lane['support']>=5 and lane['confidence']>=.62
        if not stable and (lane['support']<3 or lane['confidence']<.85):return .45
        return MAX_AGE if hidden(center,mask) else .45

    def read(self,step,roads,evidence,graph,*,occluded=None):
        # Unknown LiDAR visibility alone is not evidence of an occluding object.
        # Preserve a fresh visually supported lane unless occupied or explicitly masked.
        mask=((evidence[2]>.5)|((evidence[0]>.72)&(evidence[4]<.55))) if occluded is None else np.asarray(occluded,bool)
        if mask.shape!=(64,64):raise ValueError('invalid visibility grid')
        self.mask=mask
        self.step=step
        self.surface_observed=bool((((evidence[1]+evidence[3])>.5)&~mask).sum()>=10)
        prior=self.tracks.read(step,retention=lambda l,c:self.lifetime(l,c,mask))
        if prior.time_s<=0:self.context.clear()
        # Confirmed history alone can let the model bridge a long occlusion.
        # On reappearance, new measurements take precedence, old geometry is never re-stamped.
        self.topology_prior=self.layer(prior)
        clean=visible_graph(graph,mask)
        self.unclipped=self.guard.read(prior,roads,evidence,clean)
        if not self.refine:return self.unclipped
        return RoadMap(prior.elements,self.topology_prior['lanes'],self.topology_prior['successors'],
                       prior.time_s,prior.adjustment_m,self.unclipped.roads)

    def update(self,prior,direct,graph):
        if self.mask is None:raise RuntimeError('read the current visibility first')
        if any(l.get('source','sensor')!='sensor' or l.get('age',0)!=0 for l in graph['lanes']):
            raise ValueError('never re-ingest inferred topology')
        # A lane crossing an unknown or obstructed area must not acquire fresh support there.
        current=visible_graph(graph,self.mask)
        # The decoder gets the cropped view. Storage always transforms the original observation.
        result=super().update(self.unclipped,direct,current)
        self.unclipped=None
        self.topology=self.layer(result)
        # Navigation can read this layer. The decoder and localizer never ingest it.
        if self.surface_observed or any(l['source']=='sensor' for l in self.topology['lanes']):
            self.navigation_hint=self.context.refresh(result.roads,self.topology,surface_observed=self.surface_observed)
        else:
            self.navigation_hint=self.context.coast(self.step)
        self.mask=None
        return result

    def layer(self,local):
        graph=topology_layer(local)
        if not self.refine:return graph
        return crop_history(graph)

LO=np.array([-8.,-16.])
HI=np.array([28.,16.])

def crop_lane(lane):
    """Clip the recorded polyline to today's ego window, never extend into unseen road."""
    p=np.asarray(lane['center'])
    if ((p>=LO)&(p<=HI)).all():return lane
    v=np.diff(p,axis=0);a=p[:-1]
    fixed=np.abs(v)<1e-8
    den=np.where(fixed,1,v)
    x=(LO-a)/den;y=(HI-a)/den
    begin=np.maximum(0,np.where(fixed,-np.inf,np.minimum(x,y)).max(1))
    end=np.minimum(1,np.where(fixed,np.inf,np.maximum(x,y)).min(1))
    valid=(begin<end)&~(fixed&((a<LO)|(a>HI))).any(1)
    size=np.linalg.norm(v,axis=1);d=np.r_[0.,np.cumsum(size)]
    # If the road exits and re-enters the window keep the longest connected piece.
    pieces=[]
    for t in np.flatnonzero(valid):
        first=d[t]+begin[t]*size[t];last=d[t]+end[t]*size[t]
        if pieces and abs(first-pieces[-1][1])<1e-5:pieces[-1][1]=last
        else:pieces.append([first,last])
    if not pieces:return None
    start,stop=max(pieces,key=lambda z:z[1]-z[0])
    if stop-start<.75:return None
    samples=np.linspace(start,stop,len(p))
    clipped=dict(lane,cut_start=bool(start>.1),cut_end=bool(stop<d[-1]-.1))
    for name in ('center','left','right'):
        if name in lane:
            q=np.asarray(lane[name])
            clipped[name]=np.clip(np.column_stack([np.interp(samples,d,r) for r in q.T]),LO,HI).tolist()
    return clipped

def crop_history(graph):
    lanes=[]
    for v in graph['lanes']:
        keep=crop_lane(v) if v['age']>0 else v
        if keep is not None:lanes.append(keep)
    ids={v['id']:v for v in lanes}
    edges=[e for e in links_for(graph['successors'],lanes)
           if not (ids[e['from']].get('cut_end') or ids[e['to']].get('cut_start'))]
    return dict(graph,lanes=lanes,successors=edges)
