"""Optional V10 spatial gates and observation-clock taper on frozen V9."""
from dataclasses import replace

import torch
from torch import nn

from point_topology import file_hash,render,SUPPORT
from recovery_topology import RecoveryReadout,RecoveryTopology,components
from precision_recovery import (Refiner,bounded,features,combine,handoff,residual_weight,RESIDUAL_M)
from temporal_topology import SHIFT_M


def taper(elapsed):
    # One standard sensor lag at full strength. Fade over a keyframe interval.
    x = min(1.,max(0.,(elapsed-.4)/.2))
    return 1.-x*x*(3.-2.*x)


def clock_weight(stream):
    first = stream.reentry.first
    if first is None or not stream.reentry.weight:
        return 0.
    return taper(stream.memory.survey.clock-first)


def ramp(elapsed):
    # Half strength over the first keyframe interval, then one more interval
    # to reach full strength. Finish the taper one interval later.
    x = min(1.,max(0.,(elapsed-.2)/.2))
    y = min(1.,max(0.,(elapsed-.4)/.2))
    return (.5+.5*x*x*(3.-2.*x))*(1.-y*y)


def cautious_handoff(x,shape,steady,w):
    # Reduce the timing change a second time for geometrically divergent hypotheses.
    adapted = handoff(x,shape,steady,w)
    mask = x[:,SUPPORT]>0
    gap = ((steady-shape).norm(dim=-1)*mask).sum(1)/mask.sum(1).clamp_min(1)
    return w+(adapted-w)/(1.+(gap/.08).square())


def parts(x,delta):
    mask = (x[:,SUPPORT]>0)[:,:,None]
    shift = (delta*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True).clamp_min(1)
    return shift,(delta-shift)*mask


class AdjustmentGate(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind not in ('uniform','point'):
            raise ValueError(kind)
        self.kind = kind
        self.net = nn.Sequential(nn.Linear(196,96),nn.LayerNorm(96),nn.SiLU(),
                                 nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1 if kind=='uniform' else 13))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,z,delta):
        inputs = torch.cat([z,delta.flatten(1)/RESIDUAL_M],1)
        gate = self.net(inputs).sigmoid()
        if self.kind=='uniform':
            scaled = delta*gate[:,:,None]
        else:
            shift,shape = parts(z,delta)
            scaled = shift*gate[:,:1,None]+shape*gate[:,1:,None]
        return bounded(scaled,RESIDUAL_M)*(z[:,SUPPORT]>0)[:,:,None]

    @classmethod
    def load(cls,path,precise):
        state = torch.load(path,map_location='cpu',weights_only=True)
        if state['parent']!=file_hash(precise):
            raise ValueError('V9 checkpoint mismatch')
        net = cls(state['kind'])
        net.load_state_dict(state['gate'])
        return net.eval().requires_grad_(False)


@torch.inference_mode()
def adjust(p,pred,stream,v7,net,gate=None,*,timing='short',gain=1.,mix=1.):
    if timing not in ('v9','short','cautious','ramp','safe'):
        raise ValueError(timing)
    w = stream.reentry.weight
    if not w or not len(p.x):
        return render(p,pred)
    scale = residual_weight(stream) if timing=='v9' else clock_weight(stream)
    if timing in ('ramp','safe'):
        scale = ramp(stream.memory.survey.clock-stream.reentry.first)
    x,steady = torch.from_numpy(p.x),torch.from_numpy(pred.point_delta)
    shape = torch.from_numpy(components(p,pred.old_delta,v7,'shape')).float()
    weight = cautious_handoff if timing in ('cautious','safe') else handoff
    alpha = weight(x,shape,steady,x.new_full((len(x),),w))
    assert torch.all((alpha>=0)&(alpha<=1))
    if scale:
        z = features(x,torch.from_numpy(stream.direct),shape,steady)
        delta = net(z)
        if gate is not None:
            delta = mix*gate(z,delta)+(1.-mix)*delta
    else:
        delta = torch.zeros_like(shape)
    movement = combine(x,steady,shape,alpha,delta*(gain*scale))
    assert torch.isfinite(movement).all() and movement.norm(dim=-1).max()<=SHIFT_M+1.e-5
    g = render(p,replace(pred,point_delta=movement.numpy()))
    g.update(readout='gated',recovery_weight=float(alpha.mean()),residual_weight=scale*gain)
    return g


class GatedRecovery(RecoveryTopology):
    @classmethod
    def from_weights(cls,cuts,base,point,v7,precise,current,scene_sha,*,timing='short',mix=1.):
        model = RecoveryReadout.load(base,point,v7,scene_sha)
        net = Refiner.load(precise,v7)
        gate = AdjustmentGate.load(current,precise) if current is not None else None
        return cls(cuts,model,net,gate,timing,mix)

    def __init__(self,cuts,model,net,gate,timing,mix):
        super().__init__(cuts,model)
        if not 0.<=mix<=1.:
            raise ValueError(mix)
        self.net,self.gate,self.timing,self.mix = net,gate,timing,mix

    def step(self,step,evidence,graph,*,occluded=None):
        p = self.observe(step,evidence,graph,occluded=occluded)
        pred = self.model.predict(p)
        v7 = self.recovery.estimate(p,self.direct) if self.reentry.weight else None
        return adjust(p,pred,self,v7,self.net,self.gate,timing=self.timing,mix=self.mix)
