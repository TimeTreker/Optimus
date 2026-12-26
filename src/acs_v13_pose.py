"""Opt-in METIS pose proposals. No writeback to odometry, SD or scene memory."""
from contextvars import ContextVar
from dataclasses import replace
import math

import torch
from torch import nn
from torch.nn import functional as F

from acs_native_stream import H, W
from acs_v12 import MotionWriter, Options
from acs_v13 import ACS13


def unavailable(reason, **info):
    return dict(valid=False, reason=reason, delta=None, covariance=None, quality=0., **info)


class PoseSuggestionHead(nn.Module):
    """Estimate T_input^-1 T_corrected by local static feature registration.

    The older field has already been sampled at T_input. The independent fresh
    field must stay in the physical ego frame. All outputs are advisory only.
    """
    pitch = .4
    lever = 15.

    @torch.no_grad()
    def forward(self, older, fresh, support):
        if older.shape != fresh.shape or older.shape[:2] != (H,W) or support.shape!=(H,W):
            raise ValueError('mismatched registration fields')
        with torch.autocast(device_type=older.device.type,enabled=False):
            return self.estimate(older.float(),fresh.float(),support.bool())

    def estimate(self,old,new,mask):
        # Always evaluate both fits on the same visible support, including
        # the neighbours needed for the finite differences and interpolation.
        good = mask & old.isfinite().all(-1) & new.isfinite().all(-1)
        good = F.avg_pool2d(good.float()[None,None],5,1,2)[0,0] == 1.
        i,j = torch.where(good)
        if len(i)<120:
            return unavailable('insufficient_overlap', cells=len(i))
        test = ((i//10 + 2*(j//10))%3)==0
        if test.sum()<40 or (~test).sum()<80:
            return unavailable('insufficient_blocks', cells=len(i))
        x,y = (i+.5)*self.pitch-20, (j+.5)*self.pitch-20
        gx = (old[i+1,j]-old[i-1,j])/(2*self.pitch)
        gy = (old[i,j+1]-old[i,j-1])/(2*self.pitch)
        J = torch.stack((gx,gy,(x[:,None]*gy-y[:,None]*gx)/self.lever),-1)
        residual = new[i,j]-old[i,j]
        def solve(use):
            f,r = J[use], residual[use]
            scale = r.square().mean(1).sqrt()
            weight = (scale.median().clamp_min(1.e-5)/scale.clamp_min(1.e-5)).clamp_max(1.)
            # Normalize by channels to avoid treating correlated channels as
            # independent location samples.
            a = f.transpose(1,2)*weight[:,None,None]/r.shape[-1]
            h = (a@f).sum(0)
            if not torch.isfinite(h).all():
                return None
            eig = torch.linalg.eigvalsh(h)
            if eig[0] < 1.e-5 or eig[0]*100 < eig[2]:
                return None
            rhs = (a@r[...,None]).sum(0).flatten()
            t = torch.linalg.solve(h,rhs)
            fit = (r-(f@t)).square().mean(1)
            cov = torch.linalg.inv(h)*(weight*fit).mean().clamp_min(1.e-8)
            units = t.new_tensor([1.,1.,1/self.lever])
            return t*units,cov*units[:,None]*units[None,:]

        fit,check = solve(~test),solve(test)
        if fit is None or check is None:
            return unavailable('unobservable',cells=len(i))
        d,cov = fit
        if not torch.isfinite(d).all() or not torch.isfinite(cov).all():
            return unavailable('nonfinite_fit',cells=len(i))
        if (d[:2]-check[0][:2]).norm()>.10 or (d[2]-check[0][2]).abs()>.006:
            return unavailable('inconsistent_blocks',cells=len(i))
        if d[:2].norm()>.45 or d[2].abs()>math.radians(1.5):
            return unavailable('outside_linear_region',cells=len(i))
        c,s = d[2].cos(),d[2].sin()
        u = x*c-y*s+d[0]
        v = x*s+y*c+d[1]
        # Never compare against an extrapolated feature or change the denominator.
        if torch.max(torch.maximum((u-x).abs(),(v-y).abs()))>2*self.pitch:
            return unavailable('outside_support',cells=len(i))
        lookup = torch.stack((v/20,(u-20)/40),-1)
        warped = F.grid_sample(old.permute(2,0,1)[None],lookup[None,None],
                               align_corners=False)[0,:,0].T
        e0 = residual.square().mean(1).sqrt()
        e1 = (new[i,j]-warped).square().mean(1).sqrt()
        improvement = min(float(1-e1[m].mean()/e0[m].mean().clamp_min(1.e-7))
                          if e0[m].mean()>1.e-7 else 0. for m in [test,~test])
        if not math.isfinite(improvement) or improvement<.01:
            return unavailable('no_verified_gain',cells=len(i))
        return dict(valid=True,reason='proposal',delta=d.tolist(),covariance=cov.tolist(),
                    quality=improvement,cells=len(i))


_capture = ContextVar('acs13_measurement_inputs',default=None)


class _ObservationWriter(MotionWriter):
    def publish(self,state,v,bank):
        trace = _capture.get()
        if trace is not None:
            trace[id(v)] = (state,bank)
        return super().publish(state,v,bank)


class ACS13Pose(ACS13):
    """Separate inference entry point, parameter-compatible with ACS13.

    A proposal refers to one incoming pose version at one read deadline. The
    caller supplies the stream/pose identities and must stamp publication time.
    This module does not apply corrections, even on the next invocation.
    """
    def __init__(self,options=Options()):
        super().__init__(options)
        writer = _ObservationWriter(options)
        writer.load_state_dict(self.writer.state_dict())
        self.writer = writer
        self.pose_head = PoseSuggestionHead()

    @torch.no_grad()
    def independent_observation(self,step,trace):
        current = None
        # Re-use image and point encodings, never the current fused snapshot.
        # Only measurements made at this capture are allowed in the second view.
        for w in step.writes:
            if w.published>step.deadline or w.cutoff>w.published:
                raise ValueError('unpublished evidence')
            items = tuple(a for a in w.items if a.cap==step.cap and a.index==step.index)
            if items:
                _,bank = trace[id(w)]
                current = MotionWriter.publish(self.writer,current,replace(w,items=items),bank)
        return current

    @torch.no_grad()
    def propose(self,step,read,trace):
        if step.reset:
            return unavailable('reset')
        if not step.writes:
            return unavailable('no_write')
        prior,_ = trace[id(step.writes[0])]
        if prior is None:
            return unavailable('no_history')
        if int(prior.stamp.max())>=step.cap:
            return unavailable('non_independent_history')
        current = self.independent_observation(step,trace)
        if current is None:
            return unavailable('no_fresh_measurement',history_version=prior.version)
        # The correction under test changes the history sampling frame, never
        # the physical intra-capture motion used to de-skew current observations.
        old,os = self.writer.snapshot(prior,read)
        new,ns = self.writer.snapshot(current,step)
        common = (os>=0) & (os<step.cap) & (ns==step.cap)
        quiet = (self.writer.flow(old)[:,0].sigmoid()<.35) & (self.writer.flow(new)[:,0].sigmoid()<.35)
        active = common.any(1)&quiet
        out = self.pose_head(old.reshape(H,W,-1),new.reshape(H,W,-1),active.reshape(H,W))
        out.update(history_version=int(prior.version),history_published_us=int(prior.published),
                   sources=torch.where(common[active].any(0))[0].tolist())
        return out

    @torch.no_grad()
    def forward(self,raw,state=None,*,stream_id,pose_versions,poses=None,route_prior=None,auxiliary=False):
        if self.training:
            raise RuntimeError('pose suggestion is an inference-only prototype')
        if not stream_id or len(pose_versions)!=len(raw[0]) or any(v is None for v in pose_versions):
            raise ValueError('missing stream or input pose version')
        trace = {}
        token = _capture.set(trace)
        try:
            out = super().forward(raw,state,poses=poses,route_prior=route_prior,auxiliary=auxiliary)
        finally:
            _capture.reset(token)
        proposals=[]
        for step,read,version in zip(raw[0],out['frames'],pose_versions,strict=True):
            p = self.propose(step,read,trace)
            p.update(stream_id=stream_id,frame=int(step.frame),capture_us=int(step.cap),
                     target_us=int(step.deadline),input_version=version,input_pose=list(read.pose),
                     axes='ego_forward_m_left_m_ccw_rad',quality_calibrated=False)
            proposals.append(p)
        out['pose_suggestion'] = proposals
        return out
