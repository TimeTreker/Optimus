"""TemporalBEV scene + previous history readout + bounded local road correction."""
import numpy as np
import torch
from torch import nn
from sd_local_map import RoadMap,SDMemory,road_features,WIDTH
from temporal_map_feedback import TemporalBEVWithMap,candidates,decode_observation,emit,D,H
from local_map_memory import LocalMap,fuse_lanes

class RoadResidual(nn.Module):
    """Map-dependent residual on the existing traffic-element proposals."""
    def __init__(self):
        super().__init__()
        self.sensor=nn.Sequential(nn.Linear(D+H+17,96),nn.LayerNorm(96),nn.SiLU())
        self.road=nn.Sequential(nn.Linear(WIDTH-1,64,bias=False),nn.SiLU(),nn.Linear(64,96,bias=False))
        self.refine=nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Linear(96,17,bias=False))
        nn.init.zeros_(self.refine[0].bias)
        nn.init.zeros_(self.refine[-1].weight)
    def forward(self,x,base,r):
        # No residual for an absent, too distant or rejected prior.
        context=self.road(r[:,1:])
        raw=self.refine((1+self.sensor(torch.cat([x,base],dim=1)))*context)
        strength=r[:,:1]
        return base+torch.cat([2.2*torch.tanh(raw[:,:1]),.38*torch.tanh(raw[:,1:])],1)*strength

def fixed(head,x):
    logits,delta=head(x)
    return torch.cat((logits[:,None],delta.flatten(1)),1)

def decode(entries,p,y,order):
    return emit(entries,y[:,0].sigmoid().cpu().numpy(),p+y[:,1:].view(-1,8,2).cpu().numpy(),order)

class RoadAwareTemporalBEV(nn.Module):
    """The decoder reads a metric RoadMap. Only the memory service can see SD inputs."""
    def __init__(self,base,residual):
        super().__init__()
        self.base=base.requires_grad_(False).eval()
        self.residual=residual
    @classmethod
    def from_files(cls,scene,scene_path,history_path,sd_path):
        import hashlib
        state=torch.load(sd_path,map_location='cpu',weights_only=True)
        with open(history_path,'rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=state['history_sha']:
                raise ValueError('Wrong history decoder')
        base=TemporalBEVWithMap.from_files(scene,scene_path,history_path)
        residual=RoadResidual()
        residual.load_state_dict(state['model'])
        return cls(base,residual).eval()
    def new_stream(self,*,occlusion_aware=False,vector_memory=False,keyframes=False,protect_links=False):
        if protect_links and not keyframes:
            raise ValueError('Link preservation requires keyframe memory')
        if keyframes:
            from keyframe_memory import KeyframeMemory
            return KeyframeMemory(self.base.cuts,protect_links=protect_links)
        if vector_memory:
            from vector_memory import VectorMemory
            return VectorMemory(self.base.cuts)
        if occlusion_aware:
            from topology_memory import TopologyMemory
            return TopologyMemory(self.base.cuts)
        return SDMemory(self.base.cuts)

    def forward(self,local_map,observations,feat,scores):
        entries,n,x,p=candidates(observations.elements,local_map,feat,scores,self.base.order)
        device=next(self.parameters()).device
        with torch.autocast(device_type=device.type,enabled=False):
            z=torch.as_tensor(road_features(local_map,x),device=device)
            tx=torch.as_tensor(x,device=device)
            y=self.residual(tx,fixed(self.base.head,tx),z)
            v=decode(entries,p,y,self.base.order)
        graph=fuse_lanes(observations.graph(),local_map)[0]
        return RoadMap(v,graph['lanes'],graph['successors'],local_map.time_s,roads=local_map.roads)

    @torch.no_grad()
    def step(self,memory,step,rgb,lidar,motion,returns,*,calibration,roads=()):
        if len(rgb)!=1:raise ValueError('One memory per independent stream')
        captured=[]
        scene=self.base.scene
        layer=scene.traffic.vector.outputs['traffic_control_signal']
        hook=layer.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
        try:out=scene(rgb,lidar,motion,returns,calibration=calibration)
        finally:hook.remove()
        obj,graphs,conf=decode_observation(scene,out,self.base.cuts)
        free=out['space'].float().softmax(1)
        road=torch.nn.functional.interpolate(out['traffic']['topology'][:,:1].float().sigmoid(),
                           size=free.shape[-2:],mode='bilinear',align_corners=False)
        evidence=torch.cat([free,road],1)[0].half().cpu().numpy()
        prior=memory.read(step,roads,evidence,graphs[0])
        raw=LocalMap(obj[0],graphs[0]['lanes'],graphs[0]['successors'],prior.time_s)
        out['observation_map']=raw
        out['prior_map']=prior
        out['map']=self(prior,raw,captured[0][0].float().cpu().numpy(),conf[0].half().cpu().numpy())
        out['corrected_map']=memory.update(prior,raw.elements,graphs[0])
        if hasattr(memory,'topology'):
            from location_service import pack_topology
            out['topology_prior']=memory.topology_prior
            out['navigation_hint']=memory.navigation_hint
            out['map_fragments']=memory.topology.get('fragments',[])
            out['map_chains']=memory.topology.get('chains',[])
            out['navigation_topology']=pack_topology(memory.topology,evidence)
        return out
