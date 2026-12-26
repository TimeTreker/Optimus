"""Stages 2/3 only. Local registration with injected offsets, no pose writeback."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from acs_native import C, H, W, rotxy, bevgrid, bilinear
from acs_v13_pose import ACS13Pose, _ObservationWriter, _capture

# Small symmetric local perturbations, x forward / y left / yaw CCW.
D = math.radians(1.)
SHIFTS = ((0.,0.,0.),(.4,0.,0.),(-.4,0.,0.),(0.,.4,0.),(0.,-.4,0.),(0.,0.,D),(0.,0.,-D))
UNDO = (0,2,1,4,3,6,5)


class Registration(nn.Module):
    """Compare static descriptors using identical support across all corrections."""
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(C),nn.Linear(C,32,bias=False))

    def forward(self,old,fresh,support,xy,perturbation=0):
        points=torch.where(support)[0]
        if len(points)<120:
            return None
        # Sample the prior at T_odom * T_noise * T_candidate. No target
        # coordinates are supplied to the descriptor or cost computation.
        pts=xy[points]
        grid=bevgrid(torch.stack([rotxy(rotxy(pts,d),SHIFTS[perturbation]) for d in SHIFTS],1))
        inside=bilinear(support.view(H,W,1).float(),grid)[...,0].amin(1)>.999
        if int(inside.sum())<80:
            return None
        points=points[inside]
        field=self.project(old).reshape(H,W,-1)
        query=self.project(fresh[points])
        keys=bilinear(field,grid[inside])
        score=F.cosine_similarity(query[:,None].float(),keys.float(),dim=-1)
        return score.mean(0)*32.


def enable(net,device):
    writer=_ObservationWriter(net.options).to(device)
    writer.load_state_dict(net.writer.state_dict(),strict=True)
    net.writer=writer
    net.registration=Registration().to(device)


def register(net,raw,state):
    trace={}
    token=_capture.set(trace)
    try:
        out=net(raw,state,auxiliary=True)
    finally:
        _capture.reset(token)
    losses=[]
    # Only compare an earlier, independently published field and a fresh-only
    # observation. Sample one eligible timestamp per window to bound memory.
    for f in reversed(raw[0]):
        if f.reset or not f.writes:
            continue
        prior,_=trace[id(f.writes[0])]
        if prior is None or int(prior.stamp.max())>=f.cap:
            continue
        current=ACS13Pose.independent_observation(net,f,trace)
        if current is None:
            continue
        old,os=net.writer.snapshot(prior,f)
        with torch.no_grad():
            fresh,ns=net.writer.snapshot(current,f)
            common=((os>=0)&(os<f.cap)&(ns==f.cap)).any(1)
            static=(net.writer.flow(old)[:,0].sigmoid()<.35)&(net.writer.flow(fresh)[:,0].sigmoid()<.35)
        for i in (0,1+(f.index//2)%6):
            score=net.registration(old,fresh,common&static,net.writer.xy,i)
            if score is not None:
                losses.append(-score.log_softmax(0)[UNDO[i]])
        if losses:
            break
    return out,(torch.stack(losses).mean(),len(losses)) if losses else None
