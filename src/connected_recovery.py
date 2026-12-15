"""Optional V8 recovery with a bounded, evidence-dependent return to V6."""
from dataclasses import replace

import numpy as np
import torch

from point_topology import render,file_hash
from recovery_topology import RecoveryTopology,RecoveryReadout,components,fuse


def transition(p,w):
    # A well observed lane can rejoin the steady-state geometry earlier.
    # Recent directed confirmations matter only for linked candidates.
    degree = p.x[:,70:72].sum(1)
    confidence = p.history_weight.mean(1)
    reliable = np.where(degree>0, .5*(confidence+p.x[:,65]), confidence)
    return w+w*(1.-w)*(1.-2.*reliable)


def predict_graph(p,pred,w,estimate,adaptive=False):
    if not w:
        return render(p,pred)
    if not adaptive:
        return fuse(p,pred,w,None,estimate,'shape')
    alpha = transition(p,w)
    geom = components(p,pred.old_delta,estimate,'shape')
    delta = pred.point_delta+alpha[:,None,None]*(geom-pred.point_delta)
    if w>=1.:
        delta = geom
    out = render(p,replace(pred,point_delta=delta))
    out.update(readout='connected',recovery_weight=float(alpha.mean()) if len(alpha) else 0.)
    return out


class ConnectedRecovery(RecoveryTopology):
    """Load V7 or a V8 checkpoint explicitly. No label or schedule index in the API."""
    @classmethod
    def from_weights(cls,cuts,base,point,v7,current,scene_sha,*,adaptive=False):
        model = RecoveryReadout.load(base,point,v7,scene_sha)
        if current is not None:
            state = torch.load(current,map_location='cpu',weights_only=True)
            if state['parent']!=file_hash(v7):
                raise ValueError('V7 parent mismatch')
            model.geometry.load_state_dict(state['geometry'])
        return cls(cuts,model,adaptive=adaptive)

    def __init__(self,cuts,model,*,adaptive=False):
        super().__init__(cuts,model)
        self.adaptive = adaptive

    def step(self,step,evidence,graph,*,occluded=None):
        p = self.observe(step,evidence,graph,occluded=occluded)
        pred = self.model.predict(p)
        w = self.reentry.weight
        estimate = self.recovery.estimate(p,self.direct) if w else None
        return predict_graph(p,pred,w,estimate,self.adaptive)
