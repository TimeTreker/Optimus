"""V6. Causal confidence and point readout, downstream of unmodified V4 tracks."""
from dataclasses import dataclass
import copy
import hashlib

import numpy as np
from scipy.special import expit
import torch
from torch import nn

from keyframe_memory import KEYS, paths
from temporal_topology import (TemporalTopology, TopologyHead, edge_inputs, SHIFT_M,
                               RESTORE, KEEP, LO, HI)

HISTORY_KEEP = .20
AGE = 62
BLOCKED = 72
SUPPORT = slice(48,60)


def file_hash(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def calibration_inputs(x,logits):
    """No clip, time, absolute pose, reference or artificial mask flag."""
    x = np.asarray(x,dtype='f8')
    level = x[:,SUPPORT]
    points = x[:,:24].reshape(-1,12,2)*[28.,16.]
    length = np.linalg.norm(np.diff(points,axis=1),axis=2).sum(1)
    age,blocked = x[:,AGE],x[:,BLOCKED]
    logit = np.clip(logits,-8,8)
    connected = (x[:,70]+x[:,71])>0
    return np.column_stack([logit,age,blocked,age*blocked,logit*blocked,logit*age,
                            x[:,60:62],x[:,63:70],connected,x[:,74:76],length,
                            (level>0).mean(1),level.mean(1),level.max(1),level[:,0],level[:,-1],
                            (level.sum(1)==0),np.abs(points[:,0,1]),np.abs(points[:,-1,1])])


@dataclass
class Calibration:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray

    def predict(self,features):
        z = ((features-self.mean)/self.scale).clip(-6,6)
        return expit(z@self.coef[:-1]+self.coef[-1])

    def state(self):
        return {k:torch.tensor(v) for k,v in vars(self).items()}

    @classmethod
    def from_state(cls,state):
        return cls(**{k:v.numpy() for k,v in state.items()})


class PointGeometry(nn.Module):
    """Initialize from V5. Learn only the 12 vector residuals at supported samples."""
    def __init__(self,base):
        super().__init__()
        self.net = copy.deepcopy(base.lane)
        last = self.net[-1]
        self.net[-1] = nn.Linear(last.in_features,24)
        with torch.no_grad():
            self.net[-1].weight.copy_(last.weight[1:])
            self.net[-1].bias.copy_(last.bias[1:])
        self.requires_grad_(True)

    def forward(self,x):
        r = self.net(x).reshape(-1,12,2)
        delta = SHIFT_M*r/(1+r.square().sum(-1,keepdim=True)).sqrt()
        return delta*(x[:,SUPPORT]>0).unsqueeze(-1)


@dataclass
class Predictions:
    raw: np.ndarray
    calibrated: np.ndarray
    old_delta: np.ndarray
    point_delta: np.ndarray
    link: np.ndarray


class PointReadout:
    def __init__(self,base,geometry,calibration):
        self.base = base
        self.geometry = geometry
        self.calibration = calibration

    @classmethod
    def load(cls,base_path,path,scene_sha):
        state = torch.load(path,map_location='cpu',weights_only=True)
        if state['base']!=file_hash(base_path) or state['scene']!=scene_sha:
            raise ValueError('V6 expects the original scene and supervised V5 checkpoint')
        base = TopologyHead.load(base_path,scene_sha)
        net = PointGeometry(base)
        net.load_state_dict(state['geometry'])
        return cls(base,net.eval().requires_grad_(False),Calibration.from_state(state['calibration']))

    @torch.inference_mode()
    def predict(self,p):
        x = torch.from_numpy(p.x)
        score,delta,link = self.base(x,torch.from_numpy(edge_inputs(p)))
        raw = score.sigmoid().numpy()
        calibrated = raw.astype('f8')
        old = p.x[:,AGE]>0
        if old.any():
            features = calibration_inputs(p.x[old],score.numpy()[old])
            calibrated[old] = self.calibration.predict(features)
        return Predictions(raw,calibrated,delta.numpy(),self.geometry(x).numpy(),link.sigmoid().numpy())


def render(p,pred,*,calibrate=True,pointwise=True,guard=True):
    """No destructive decision on a wholly masked history lane when guard is on."""
    lanes = p.graph['lanes']
    ids = [v['id'] for v in lanes]
    history = p.x[:,AGE]>0
    hold = history & (p.x[:,BLOCKED]>=1.) & guard
    edges = [dict(e) for e in p.graph['successors']]
    for k,(a,b) in enumerate(p.pair):
        if p.edge[k,0] or hold[a] or hold[b] or pred.link[k]<RESTORE:
            continue
        edges.append({'from':ids[a],'to':ids[b],'source':'history','age':float(p.last_vote[k]),
                      'confidence':float(pred.link[k]),'votes':int(round(p.edge[k,9]*8))})
    protected = {e[k] for e in edges for k in ('from','to')}
    strength = p.history_weight
    active = strength.any(1)
    movable = strength>0 if pointwise else np.broadcast_to(active[:,None],strength.shape)
    movable = movable & ~hold[:,None]
    delta = pred.point_delta if pointwise else pred.old_delta
    base = paths(lanes)
    # Apply the mask after clipping as well. Even out-of-window side points with
    # zero temporal support must remain bit-identical to the V4 readout.
    curves = np.where(movable[:,None,:,None],np.clip(base+delta[:,None],LO,HI),base)
    confidence = pred.calibrated if calibrate else pred.raw
    output = []
    for i,lane in enumerate(lanes):
        old = history[i]
        threshold = HISTORY_KEEP if calibrate and old else KEEP
        if (active[i] and not hold[i] and ids[i] not in protected and confidence[i]<threshold):
            continue
        item = dict(lane)
        if old or active[i]:
            item.update(match_score=float(confidence[i]),raw_match_score=float(pred.raw[i]),
                        calibrated=bool(old and calibrate),held=bool(hold[i]))
        if movable[i].any():
            shift = np.linalg.norm(curves[i,0]-base[i,0],axis=1)
            item.update(source='temporal',observation_source=lane['source'],shift_m=float(shift.mean()),
                        supported=(strength[i]>0).tolist(),moved=(shift>1.e-7).tolist())
            item.update({k:q.tolist() for k,q in zip(KEYS,curves[i])})
        output.append(item)
    return dict(p.graph,lanes=output,successors=edges,chains=[],readout='pointwise')


class PointTopology(TemporalTopology):
    """One stream per independent clip. sensor_step retains all other scene outputs."""
    def __init__(self,cuts,model,*,calibrate=True,pointwise=True,guard=True):
        super().__init__(cuts)
        self.model = model
        self.options = dict(calibrate=calibrate,pointwise=pointwise,guard=guard)

    def step(self,step,evidence,graph,*,occluded=None):
        p = self.observe(step,evidence,graph,occluded=occluded)
        return render(p,self.model.predict(p),**self.options)
