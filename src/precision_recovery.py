"""Optional V9 readout on frozen V7. No target, clip ID or frame index at inference."""
from dataclasses import replace
import numpy as np
import torch
from torch import nn

from point_topology import SUPPORT,render,file_hash
from recovery_topology import RecoveryTopology,RecoveryReadout,components
from temporal_topology import SHIFT_M
from topology_memory import MAX_AGE

RESIDUAL_M = .18


def bounded(x,radius):
    return x * (radius / x.norm(dim=-1,keepdim=True).clamp_min(radius))


def features(x,direct,shape,steady):
    # Tangent follows the ordering of the observed lane, including curved lanes.
    xy = x[:,:24].reshape(-1,12,2)*x.new_tensor([28.,16.])
    tangent = torch.gradient(xy,dim=1)[0]
    tangent = tangent/tangent.norm(dim=2,keepdim=True).clamp_min(1.e-4)
    return torch.cat([x,direct.flatten(1)*3,shape.flatten(1)*3,
                      (steady-shape).flatten(1)*3,tangent.flatten(1)],1)


def handoff(x,shape,steady,w):
    # Limit timing changes when the two geometries disagree. Weak observations
    # postpone the return, repeat confirmations accelerate it.
    valid = x[:,SUPPORT]>0
    gap = ((steady-shape).norm(dim=-1)*valid).sum(1)/valid.sum(1).clamp_min(1)
    trust = x[:,SUPPORT].mean(1)
    linked = x[:,70:72].sum(1)>0
    trust = torch.where(linked,(trust+x[:,65])*.5,trust)
    return w+w*(1-w)*(1-2*trust)/(1+(gap/.08).square())


class Refiner(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind not in ('rigid','precise'):
            raise ValueError(kind)
        self.kind = kind
        self.net = nn.Sequential(nn.Linear(172,128),nn.LayerNorm(128),nn.SiLU(),
                                 nn.Linear(128,96),nn.SiLU(),nn.Linear(96,2 if kind=='rigid' else 26))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,z):
        y = self.net(z)
        shift = y[:,None,:2]
        if self.kind=='precise':
            local = y[:,2:].reshape(-1,12,2)
            shift = shift+local-local.mean(1,keepdim=True)
        return RESIDUAL_M * shift / (1.+shift.square().sum(-1,keepdim=True)).sqrt()

    @classmethod
    def load(cls,path,v7):
        state = torch.load(path,map_location='cpu',weights_only=True)
        if state['parent']!=file_hash(v7) or state['limit']!=RESIDUAL_M:
            raise ValueError('V9 parent or displacement limit mismatch')
        net = cls(state['kind'])
        net.load_state_dict(state['geometry'])
        return net.eval().requires_grad_(False)


def combine(x,steady,shape,alpha,delta):
    update = delta*(x[:,SUPPORT]>0).unsqueeze(-1)
    target = bounded(shape+update,SHIFT_M)
    return steady+alpha[:,None,None]*(target-steady)


def residual_weight(stream):
    """Keep the refiner over one sensor lag, taper before the return to V6."""
    if stream.reentry.first is None or not stream.reentry.weight:
        return 0.
    elapsed = stream.memory.survey.clock-stream.reentry.first
    x = min(1.,max(0.,(elapsed-.4)/(.5*MAX_AGE-.4)))
    return 1.-x*x*(3.-2.*x)


@torch.inference_mode()
def refine(p,pred,w,estimate,direct,net,timing=True,scale=1.):
    if not w or not len(p.x):
        return render(p,pred)
    anchor = components(p,pred.old_delta,estimate,'shape')
    x,steady,shape = map(torch.from_numpy,(p.x,pred.point_delta,anchor))
    shape = shape.float()
    alpha = x.new_full((len(x),),w)
    if timing:
        alpha = handoff(x,shape,steady,alpha)
    assert torch.all((alpha>=0)&(alpha<=1))
    delta = net(features(x,torch.from_numpy(direct),shape,steady)) if net is not None else torch.zeros_like(shape)
    movement = combine(x,steady,shape,alpha,delta*scale)
    assert torch.isfinite(movement).all() and movement.norm(dim=-1).max()<=SHIFT_M+1.e-5
    g = render(p,replace(pred,point_delta=movement.numpy()))
    g.update(readout='precision',recovery_weight=float(alpha.mean()),residual_weight=scale if net is not None else 0.)
    return g


class PrecisionRecovery(RecoveryTopology):
    @classmethod
    def from_weights(cls,cuts,base,point,v7,current,scene_sha,*,timing=True,early=False):
        model = RecoveryReadout.load(base,point,v7,scene_sha)
        net = Refiner.load(current,v7) if current is not None else None
        return cls(cuts,model,net,timing,early)

    def __init__(self,cuts,model,net,timing=True,early=False):
        super().__init__(cuts,model)
        self.net,self.timing,self.early = net,timing,early

    def step(self,step,evidence,graph,*,occluded=None):
        p = self.observe(step,evidence,graph,occluded=occluded)
        pred = self.model.predict(p)
        w = self.reentry.weight
        estimate = self.recovery.estimate(p,self.direct) if w else None
        scale = residual_weight(self) if self.early else 1.
        return refine(p,pred,w,estimate,self.direct,self.net,self.timing,scale)
