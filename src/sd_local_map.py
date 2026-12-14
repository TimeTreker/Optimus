"""Road-level SD prior and local, reversible trust. Distances in ego metres, x forward, y right."""
from collections import defaultdict
from dataclasses import dataclass,field
import xml.etree.ElementTree as XML
import numpy as np
from scipy.spatial import cKDTree
from local_map_memory import LocalMap,MapMemory

def metric(lat,lon):
    return np.array([(lon-2.1)*np.cos(np.deg2rad(41.5)),41.5-lat])*111319.49079

class NavigationRoads:
    """Consume directed SD roads, junction tags and road links only. Do not load lane or paint data."""
    def __init__(self,path):
        doc=XML.parse(path)
        nodes={n.get('id'):metric(float(n.get('lat')),float(n.get('lon'))) for n in doc.iter('node')}
        links=[];starts={};ends={};segments=[];junction=[];self.next=defaultdict(list)
        for way in doc.iter('way'):
            tags={t.get('k'):t.get('v') for t in way.iter('tag')}
            ids=[n.get('ref') for n in way.iter('nd')]
            if tags.get('optimus:connector')=='yes':
                links.append((ids[0],ids[-1]));continue
            if not tags.get('highway'):continue
            p=np.array([nodes[i] for i in ids])
            s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
            # ~12 m sampling, 2 m quantization. Match shared endpoints after rounding.
            grid=np.linspace(0,s[-1],max(1,round(s[-1]/12))+1)
            q=2*np.round(np.column_stack([np.interp(grid,s,v) for v in p.T])/2)
            begin=len(segments)
            for a,b in zip(q,q[1:]):
                if np.array_equal(a,b):continue
                if len(segments)>begin:self.next[len(segments)-1].append(len(segments))
                segments.append([a,b]);junction.append(tags.get('junction')=='yes')
            if len(segments)>begin:
                starts[ids[0]]=begin;ends[ids[-1]]=len(segments)-1
        for a,b in links:
            if a in ends and b in starts:self.next[ends[a]].append(starts[b])
        self.p=np.array(segments)
        self.junction=np.array(junction)
        self.tree=cKDTree(self.p.mean(1))

    def local(self,lat,lon,compass,offset=(0.,0.),*,margin=0.):
        if not np.isfinite([lat,lon,compass,*offset]).all():return []
        center=metric(lat,lon)+np.asarray(offset)
        yaw=compass-np.pi/2
        c,s=np.cos(yaw),np.sin(yaw)
        indices=np.array(sorted(self.tree.query_ball_point(center,45+margin)),dtype=int)
        p=(self.p[indices]-center)@np.array([[c,-s],[s,c]])
        use=((p.max(1)>np.array([-9,-17])-margin)&(p.min(1)<np.array([29,17])+margin)).all(1)
        visible=set(indices[use])
        return [dict(id=int(i),points=q.tolist(),junction=bool(self.junction[i]),
                     successors=[int(j) for j in self.next[i] if j in visible])
                for i,q in zip(indices[use],p[use])]

@dataclass
class RoadMap(LocalMap):
    roads:list=field(default_factory=list)
    @classmethod
    def enrich(cls,base,roads):
        return cls(base.elements,base.lanes,base.successors,base.time_s,base.adjustment_m,roads)

def advance(record,verdict):
    """Independent support/contradiction only. Unknown or blocked never invents a road closure."""
    good,bad,blocked=record
    if verdict==1:
        good=min(6,good+1);bad=max(0,bad-1)
        if good>=3 and bad==0:blocked=False
    elif verdict==-1:
        good=0;bad=min(3,bad+1)
        if bad>=3:blocked=True
    else:good=max(0,good-1)
    if blocked:status,trust='invalidated',0.
    elif bad:status,trust='conflict',0.
    elif verdict==0 and good:status,trust='occluded',.24
    elif good>=2:status,trust='confirmed',min(.9,.48+.07*good)
    else:status,trust='prior',.32 if good else .14
    return (good,bad,blocked),status,trust

class RoadGuard:
    """Filter the SD component of the local map with independent sensor heads."""
    def __init__(self):
        self.state={}

    def read(self,prior,roads,evidence,graph):
        if prior.time_s<=0:self.state.clear()
        if not roads:
            self.state.clear()
            return RoadMap.enrich(prior,[])
        p=np.asarray([r['points'] for r in roads],np.float32)
        u=p[:,1]-p[:,0];u/=np.maximum(1.e-5,np.linalg.norm(u,axis=1,keepdims=True))
        samples=p[:,0,None]+(p[:,1,None]-p[:,0,None])*np.linspace(.05,.95,7)[None,:,None]
        ij=np.floor((samples+[8,16])*[64/36,2]).astype(int)
        inside=((ij>=0)&(ij<64)).all(2)
        i,j=ij.clip(0,63).transpose(2,0,1)
        unknown,free,occupied,outside,road=evidence[:,i,j].astype('f4')
        ok=inside & (occupied<.48)
        pos=((road>.60)&(free>.28)&ok).sum(1)
        neg=((road<.3)&(outside>.48)&ok).sum(1)
        # Reject an opposite direction only next to an independently observed oriented lane.
        wrong=np.zeros(len(roads),bool)
        lanes=[l['center'] for l in graph['lanes'] if l['confidence']>.65]
        if lanes:
            lines=np.array(lanes)
            centers=lines[:,1:-1].reshape(-1,2)
            tangent=(lines[:,2:]-lines[:,:-2]).reshape(-1,2)
            tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1.e-4)
            distance,ix=cKDTree(centers).query(samples)
            wrong=(((tangent[ix]*u[:,None]).sum(2)<-.65)&(distance<2.)&inside).sum(1)>=3
        decisions=np.where((neg>=3)&(neg>pos) | wrong,-1,np.where((pos>=3)&(pos>neg),1,0))
        clean=[];updated={}
        for k,r in enumerate(roads):
            uid=r['id']
            record,status,trust=advance(self.state.get(uid,(0,0,False)),int(decisions[k]))
            updated[uid]=record
            clean.append(dict(r,state=status,trust=trust,support=record[0],contradictions=record[1],
                              visible_support=float(pos[k]/7),source='sd'))
        self.state=updated
        index={r['id']:r for r in clean if r['trust']>0}
        for r in clean:
            # Untrusted segments and disconnected links cannot enter the map decoder.
            r['successors']=[j for j in r['successors'] if r['trust']>0 and j in index and
                 np.linalg.norm(np.subtract(r['points'][1],index[j]['points'][0]))<=4.]
        return RoadMap.enrich(prior,clean)

class SDMemory:
    """One per vehicle. Direct sensor tracks and navigation evidence have distinct provenance."""
    def __init__(self,cuts):
        self.tracks=MapMemory(cuts)
        self.guard=RoadGuard()
    def read(self,step,roads,evidence,graph):
        return self.guard.read(self.tracks.read(step),roads,evidence,graph)
    def update(self,prior,direct,graph):
        return RoadMap.enrich(self.tracks.update(prior,direct,graph),prior.roads)

WIDTH=16
def road_features(local_map,x):
    """Read explicit accepted geometry and topology near existing candidates. Never add proposals."""
    out=np.zeros((len(x),WIDTH),np.float32)
    roads=[r for r in local_map.roads if r['trust']>0]
    if not roads or not len(x):return out
    index={r['id']:i for i,r in enumerate(roads)}
    p=np.array([r['points'] for r in roads],'f4')
    v=p[:,1]-p[:,0]
    length=np.maximum(np.linalg.norm(v,axis=1),1.e-4)
    u=v/length[:,None]
    center=x[:,54:56]*[28,16]
    a=center[:,None]-p[None,:,0]
    t=np.minimum(np.maximum((a*u).sum(-1),0),length)
    diff=a-u*t[:,:,None]
    dist=np.linalg.norm(diff,axis=2)
    trust=np.array([r['trust'] for r in roads])
    at=np.argmin(dist+.75*(1.-trust),axis=1)
    k=np.arange(len(x))
    d=dist[k,at];b=diff[k,at];w=u[at];along=t[k,at]
    side=b[:,1]*w[:,0]-b[:,0]*w[:,1]
    # Connection fan left, straight, right, with evidence inherited from both endpoints.
    turns=np.zeros((len(roads),3))
    for i,r in enumerate(roads):
        for uid in r['successors']:
            j=index.get(uid)
            if j is None:continue
            sine=u[i,0]*u[j,1]-u[i,1]*u[j,0]
            turns[i,0 if sine<-.3 else 2 if sine>.3 else 1]=min(trust[i],trust[j])
    props=np.array([[r['junction'],r['support']/6,r['visible_support'],r['trust']] for r in roads])
    out[:,0]=trust[at]*np.clip(1.-d/10.,0.,1.)
    out[:,1:]=np.column_stack((b/6,w,d/6,side/6,along/12,(length[at]-along)/12,props[at],turns[at]))
    out[out[:,0]<=0]=0
    return out
