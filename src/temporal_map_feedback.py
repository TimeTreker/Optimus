"""Optional trainable map decoder of TemporalBEV. Input/output maps are explicit metric geometry."""
import hashlib
import numpy as np
import torch
from torch import nn
from shapely.geometry import Polygon
from local_map_memory import (LINE,LocalMap,MapMemory,associate,vertices,with_points,
                              group,fuse_lanes,lifetime,orders)
from traffic_vectors import SIZE
from semantic_vectors import STYLES
from town15_element_targets import SHAPES

D=24+8+16+6+2+8+4
H=16+8
SCALE=np.array([36/SIZE[0],32/SIZE[1]],np.float32)
ORIGIN=np.array([-8,-16],np.float32)
FLOOR=.22

def decode_observation(scene,out,thresholds):
    raw=out['traffic']
    vectors=scene.traffic.vector.decode({k:raw['vectors'][k].float() for k in thresholds},
                    {k:min(v,FLOOR) for k,v in thresholds.items()},include_cells=True)
    lanes={k:v.float().cpu() for k,v in raw['lanes'].items() if k!='tokens'}
    graphs=[scene.traffic.graph.decode(lanes,i) for i in range(len(vectors))]
    scores=torch.stack([raw['vectors'][k][:,0] for k in thresholds],1).float().sigmoid()
    return vectors,graphs,scores

def candidates(objects,prior,feat,scores,order):
    """All features are constructed before labels. First n rows are independent observations."""
    sensed=[m for m in objects if m['score']>=(.46 if m['kind'] in LINE else .30)]
    # Keep one real weak hypothesis even in an empty frame. If the sparse list is
    # completely empty, decode the strongest signal heatmap cell as a point proposal.
    # This fallback never writes a track or uses target coordinates.
    if not any(v['kind']!='stop_line' for v in sensed):
        weak=next((v for v in objects if v['kind']!='stop_line'),None)
        if weak is None:
            key='traffic_control_signal'
            heat=scores[order.index(key)]
            cell=list(map(int,np.unravel_index(heat.argmax(),heat.shape)))
            xy=ORIGIN+(np.asarray(cell)+.5)*SCALE
            weak=dict(kind=key,geometry='Point',points=[xy.tolist()],score=float(heat[tuple(cell)]),cell=cell)
        sensed.append(weak)
    pairs=associate(sensed,prior.elements)
    used={j for j,_,_ in pairs.values()}
    entries=sensed+[p for j,p in enumerate(prior.elements) if j not in used]
    n=len(sensed)
    x=np.zeros((len(entries),D+H),np.float32)
    p=np.zeros((len(entries),8,2),np.float32)
    ix=np.empty((len(entries),2),np.int64)
    for i,item in enumerate(entries):
        pts=vertices(item)
        num=len(pts);center=pts.mean(0)
        p[i,:num]=pts
        kind=item['kind'];k=order.index(kind)
        x[i,24+k]=1
        x[i,32:32+num*2]=((pts-center)/5).ravel()
        if item.get('style') in STYLES:x[i,48+STYLES.index(item['style'])]=1
        x[i,54:56]=center/[28,16]
        ix[i]=item['cell'] if i<n else np.floor((center-ORIGIN)/SCALE)
        if i<n:
            x[i,64:68]=[item['score'],1,*(center-ORIGIN-(ix[i]+.5)*SCALE)]
        if i>=n or i in pairs:
            if i<n:
                j,old,err=pairs[i];v=prior.elements[j]
            else:
                old=pts;err=0.;v=item
            x[i,D:D+2*num]=(old-pts).ravel()
            x[i,D+16:]=[1,v['score'],min(v['support']/5,1),v['age']/lifetime(kind),v['sigma'],
                       err,float(v['support']>=2),float(i>=n)]
    ix=np.clip(ix,0,np.array(SIZE)-1)
    x[:,:24]=feat[:,ix[:,0],ix[:,1]].T
    x[:,56:64]=scores[:,ix[:,0],ix[:,1]].T
    return entries,n,x,p

class MapReadout(nn.Module):
    """Score and refine geometry using current visual context and the prior local map."""
    def __init__(self):
        super().__init__()
        self.sensor=nn.Sequential(nn.Linear(D,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96))
        self.history=nn.Sequential(nn.Linear(H,64),nn.SiLU(),nn.Linear(64,96))
        self.fuse=nn.Sequential(nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,128),nn.SiLU(),
                                nn.Linear(128,96),nn.SiLU(),nn.Linear(96,18))
    def forward(self,x):
        feat,h=x[:,:D],x[:,D:]
        hidden=self.sensor(feat)+h[:,16:17]*self.history(h)
        y=self.fuse(hidden)
        offset=y[:,2:].tanh()*.72+y[:,1:2].sigmoid()*h[:,:16]
        return y[:,0],offset.view(-1,8,2)

def emit(entries,score,pts,order,limit=.5):
    out=[]
    for i in np.argsort(-score):
        v=entries[i];k=v['kind'];s=float(score[i])
        # Painted stops have positive-only supervision: preserve the sensor threshold,
        # allow only short carry from repeat observations. The learned layer refines shape.
        if k=='stop_line':
            if v['score']<.8:continue
            if 'age' in v and (v['age']>.31 or v['support']<2):continue
            s=v['score']
        elif s<limit:continue
        q=pts[i,:SHAPES[k]]
        if not np.isfinite(q).all():continue
        if v['geometry']=='Polygon':
            poly=Polygon(q)
            if not poly.is_valid or poly.area<.25:continue
        if v['geometry']=='LineString' and np.linalg.norm(np.diff(q,axis=0),axis=-1).sum()<.65:continue
        item=with_points(v,q)
        item.update(score=float(s),source='history' if 'age' in v else 'current')
        out.append(item)
    return out

def read_map(head,observations,graph,local_map,feat,scores,order):
    entries,n,x,p=candidates(observations,local_map,feat,scores,order)
    device=next(head.parameters()).device
    logits,delta=head(torch.from_numpy(x).to(device))
    items=emit(entries,logits.detach().sigmoid().cpu().numpy(),p+delta.detach().cpu().numpy(),order)
    return items,fuse_lanes(graph,local_map)[0]

class TemporalBEVWithMap(nn.Module):
    """Causal streaming facade around the scene network, with an explicit LocalMap input.
    Call forward with one sensor timestamp and its short visual history. Map state is external.
    """
    def __init__(self,scene,cuts,order,head):
        super().__init__()
        self.scene=scene.requires_grad_(False).eval()
        self.head=head
        self.cuts={k:cuts[k] for k in order}
        self.order=order

    @classmethod
    def from_files(cls,scene,base_path,feedback_path):
        """Load on CPU into an existing perception-only scene architecture."""
        adapter=torch.load(feedback_path,map_location='cpu',weights_only=True)
        with open(base_path,'rb') as stream:
            sha=hashlib.sha256()
            for block in iter(lambda:stream.read(1<<20),b''):sha.update(block)
            if adapter['base']['checkpoint']!=sha.hexdigest():
                raise ValueError('Feedback weights were trained with a different scene checkpoint')
            stream.seek(0)
            source=torch.load(stream,map_location='cpu',weights_only=True)
        cuts=scene.restore_scene(source)
        if cuts!=adapter['base']['cuts']:raise ValueError('Unexpected observation thresholds')
        head=MapReadout()
        head.load_state_dict(adapter['model'])
        return cls(scene,cuts,adapter['base']['order'],head).eval()

    def new_stream(self):
        return MapMemory(self.cuts)

    @torch.no_grad()
    def forward(self,rgb,lidar,motion,returns,*,calibration,local_map):
        if len(rgb)!=1:raise ValueError('One stream per LocalMap')
        captured=[]
        layer=self.scene.traffic.vector.outputs['traffic_control_signal']
        hook=layer.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
        try:out=self.scene(rgb,lidar,motion,returns,calibration=calibration)
        finally:hook.remove()
        objects,graphs,conf=decode_observation(self.scene,out,self.cuts)
        with torch.autocast(device_type=rgb.device.type,enabled=False):
            updated,graph=read_map(self.head,objects[0],graphs[0],local_map,
                 captured[0][0].float().cpu().numpy(),conf[0].half().float().cpu().numpy(),self.order)
        out['observation_map']=LocalMap(objects[0],graphs[0]['lanes'],graphs[0]['successors'],local_map.time_s)
        out['map']=LocalMap(updated,graph['lanes'],graph['successors'],local_map.time_s)
        return out

    @torch.no_grad()
    def step(self,memory,step,*args,**kw):
        prior=memory.read(step)
        result=self.forward(*args,local_map=prior,**kw)
        direct=result['observation_map']
        result['prior_map']=prior
        result['corrected_map']=memory.update(prior,direct.elements,direct.graph())
        return result
