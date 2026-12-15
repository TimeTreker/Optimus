"""Recovery readout for MetisBEV. No frame numbers, reference, route or outage flags."""
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from point_topology import PointTopology, PointReadout, file_hash, render, SUPPORT
from temporal_topology import NODE, SHIFT_M
from topology_memory import MAX_AGE


def current_residual(p, tracks, raw):
    """Undo the same-frame smoothing at corresponding points, only for fresh full lanes."""
    direct = {v['id']:v for v in raw['lanes']}
    slots = {v['id']:v['_slot'] for v in tracks if not v['age']}
    result = np.zeros((len(p.x),12,2),'f4')
    for i,l in enumerate(p.graph['lanes']):
        if l['age'] or l.get('cut_start') or l.get('cut_end'):
            continue
        delta = np.subtract(direct[slots[l['id']]]['center'],l['center'])
        size = np.linalg.norm(delta,axis=-1,keepdims=True)
        result[i] = delta*np.minimum(1.,SHIFT_M/np.maximum(1.e-6,size))
    return result


class Reacquisition:
    """Use time since actual observations and the rolling survey, independent of the test clock."""
    def __init__(self):
        self.last = self.first = None
        self.weight = 0.

    def update(self,clock,p,surface):
        # Survey resets on pose / clock discontinuity. A new clip is not an outage.
        if clock<=0:
            self.__init__()
        fresh = any(l['age']==0 for l in p.graph['lanes'])
        if (fresh or surface) and self.last is not None and clock-self.last>MAX_AGE+1.e-6:
            self.first = clock
        if fresh or surface:
            self.last = clock
        if self.first is not None and clock-self.first>=MAX_AGE:
            self.first = None
        # Return smoothly to V6 as the buffer refills over a full history horizon.
        if self.first is None or not fresh:
            self.weight = 0.
        else:
            x = max(0.,min(1.,2*(clock-self.first)/MAX_AGE-1.))
            self.weight = 1.-x*x*(3.-2.*x)
        return self.weight


class RecoveryGeometry(nn.Module):
    """Read fresh-minus-smoothed offsets alongside pointwise historical projections."""
    def __init__(self,base):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NODE+24,96),nn.LayerNorm(96),nn.SiLU(),
                                 nn.Linear(96,96),nn.SiLU(),nn.Linear(96,24))
        with torch.no_grad():
            self.net[0].weight[:,:NODE].copy_(base.lane[0].weight)
            self.net[0].weight[:,NODE:].zero_()
            self.net[0].bias.copy_(base.lane[0].bias)
            for i in (1,3):
                self.net[i].load_state_dict(base.lane[i].state_dict())
            self.net[-1].weight.copy_(base.lane[-1].weight[1:])
            self.net[-1].bias.copy_(base.lane[-1].bias[1:])

    def forward(self,x,direct):
        z = torch.cat([x,direct.flatten(1)],1)
        r = self.net(z).view(-1,12,2)
        return SHIFT_M*r/(1.+r.square().sum(-1,keepdim=True)).sqrt()*(x[:,SUPPORT]>0).unsqueeze(-1)


class RecoveryReadout:
    def __init__(self,point,geometry):
        self.point,self.geometry = point,geometry

    @classmethod
    def load(cls,base_path,point_path,path,scene_sha):
        point = PointReadout.load(base_path,point_path,scene_sha)
        state = torch.load(path,map_location='cpu',weights_only=True)
        if state['point']!=file_hash(point_path):
            raise ValueError('V6 checkpoint mismatch')
        net = RecoveryGeometry(point.base)
        net.load_state_dict(state['geometry'])
        return cls(point,net.eval().requires_grad_(False))

    @torch.inference_mode()
    def estimate(self,p,direct):
        return self.geometry(torch.from_numpy(p.x),torch.from_numpy(direct)).numpy()


def components(p,old,estimate,method):
    """Combine translation, shape or directional information on the overlap only."""
    valid = (p.history_weight>0)[:,:,None]
    diff = (estimate-old)*valid
    if method in ('lateral','longitudinal'):
        center = p.x[:,:24].reshape(-1,12,2)*np.array([28.,16.],dtype='f4')
        t = np.gradient(center,axis=1)
        t /= np.maximum(1.e-6,np.linalg.norm(t,axis=-1,keepdims=True))
        along = (diff*t).sum(-1,keepdims=True)*t
        update = along if method=='longitudinal' else diff-along
    else:
        shift = diff.sum(axis=1,keepdims=True)/valid.sum(axis=1,keepdims=True).clip(1)
        update = shift if method=='translation' else diff-shift
    delta = old+.5*update
    return delta*np.minimum(1.,SHIFT_M/np.maximum(1.e-6,np.linalg.norm(delta,axis=-1,keepdims=True)))


def fuse(p,pred,weight,direct,estimate,method):
    if weight<=0 or method=='guarded':
        return render(p,pred)
    if method=='anchor':
        # Current observation as a conservative alternative to historical correction.
        target = np.where((p.x[:,62]==0)[:,None,None],direct,0.)
    elif method=='masked':
        target = pred.old_delta
    elif method=='learned':
        target = estimate
    elif method in ('lateral','longitudinal','translation','shape'):
        target = components(p,pred.old_delta,estimate,method)
    elif method in ('blend','quarter','support','fresh','confirmed','confidence'):
        # V5 is a joint geometry/precision head. Give the recovery specialist
        # at most half of the correction, conditioned on independent evidence.
        if method=='support':
            alpha = .5*p.history_weight[:,:,None]
        elif method=='fresh':
            alpha = .5*(p.x[:,62]==0)[:,None,None]
        elif method=='confirmed':
            alpha = .5*((p.x[:,62]==0) & (p.x[:,65]>0))[:,None,None]
        elif method=='confidence':
            alpha = .5*pred.raw[:,None,None]
        else:
            alpha = .25 if method=='quarter' else .5
        target = (1.-alpha)*pred.old_delta+alpha*estimate
    else:
        raise ValueError(method)
    delta = target if weight>=1 else pred.point_delta+weight*(target-pred.point_delta)
    out = render(p,replace(pred,point_delta=delta))
    out.update(readout='recovery',recovery_weight=weight)
    return out


class RecoveryTopology(PointTopology):
    """One independent stream. Disabling fusion uses the full V6 guard."""
    def __init__(self,cuts,model,*,method='shape'):
        super().__init__(cuts,model.point)
        self.recovery = model
        self.reentry = Reacquisition()
        self.method = method

    def observe(self,step,evidence,graph,*,occluded=None):
        p = super().observe(step,evidence,graph,occluded=occluded)
        self.reentry.update(self.memory.survey.clock,p,self.memory.surface_observed)
        self.direct = (current_residual(p,self.memory.tracks.state.lanes,graph)
                       if self.reentry.weight>0 else None)
        return p

    def step(self,step,evidence,graph,*,occluded=None):
        p = self.observe(step,evidence,graph,occluded=occluded)
        pred = self.model.predict(p)
        est = self.recovery.estimate(p,self.direct) if self.reentry.weight>0 else None
        return fuse(p,pred,self.reentry.weight,self.direct,est,self.method)
