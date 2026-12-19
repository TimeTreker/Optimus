"""Late, lateral-only history correction and evidence-based yaw registration."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

from metis_camera_map import CameraMapAttention


class GuardedCameraMap(CameraMapAttention):
    def __init__(self):
        super().__init__()
        # Learn only the gain. The direction follows the observed image gradient.
        self.pose[-1]=nn.Linear(64,1)
        nn.init.zeros_(self.pose[-1].weight)
        nn.init.zeros_(self.pose[-1].bias)
        self.write_gate=nn.Sequential(nn.Conv2d(40,16,1),nn.SiLU(),nn.Conv2d(16,1,1))
        nn.init.constant_(self.write_gate[-1].bias,1.)
        self.lateral=nn.Sequential(nn.Linear(48+5+2,48),nn.SiLU(),nn.Linear(48,2))
        nn.init.normal_(self.lateral[-1].weight,std=.001)
        nn.init.zeros_(self.lateral[-1].bias)

    def write_stream(self,enc,appearance,visible,lidar,step,previous,lanes,*,select=True):
        # At t, all four cameras read the *same* warped t-1 bank before any writes.
        # A readout can control acceptance but is never part of the deposited value.
        old=appearance.new_zeros((1,22,32,32)) if previous is None else previous
        history=[]
        writes=[]
        for i in range(len(appearance)):
            sl=slice(i,i+1)
            motion=step[sl]
            ok=motion.isfinite().all(-1)
            past=enc.warp_old(old,torch.where(ok[:,None],motion,0.))*ok[:,None,None,None]
            history.append(past)
            image=appearance[sl]
            scan=lidar[sl]
            mask=visible[sl]
            prior=torch.cat((lanes[sl],past),1)
            context,mass,valid=self.attend(image,mask,scan,prior)
            v=image.size(1)
            lv=scan[:,None].expand(-1,v,-1,-1,-1)
            support=past[:,None,-1:].clamp(0,1)
            previous_scan=past[:,None,16:21]/support.clamp_min(.15)
            disagreement=(lv-previous_scan).abs().mean(2,keepdim=True)*support
            cue=torch.cat((image,context,lv,mass,disagreement,support.expand_as(mass)),2)
            learned=self.write_gate(cue.flatten(0,1)).unflatten(0,(1,v)).sigmoid()
            # In unobserved cells bootstrap from current evidence. In overlapping cells
            # split one write budget, rather than counting the observation twice.
            quality=(1-support)*.9+support*learned if select else torch.ones_like(learned)
            low=(scan[:,:1]>0).float()
            w=quality*valid*(.35+.65*low[:,None])/valid.sum(1,keepdim=True).clamp_min(1.)
            writes.append(w)
            alpha=w.sum(1).clamp(0,1)
            now=torch.cat(((w*image).sum(1),alpha*scan,alpha),1)
            old=now+.94*(1-alpha)*past
        return torch.cat(history),old,torch.cat(writes)

    def augment(self,rig):
        # Transient optical metadata errors, including clean samples. The camera height
        # and pitch remain uncertain nuisance parameters. No nominal table at inference.
        n,v=rig.shape[:2]
        noise=(torch.rand((n,v,7),device=rig.device)*2-1)*self.units
        scale=noise.new_tensor([.12,.12,.18,1.,.12,.12,.12])
        corrupt=torch.rand((n,v,1),device=rig.device)>.45
        return rig+F.pad(noise*scale*corrupt,(0,2))

    def estimate(self,images,coarse,lidar,past):
        y,visible=self.sample(images,coarse)
        ctx,mass,valid=self.attend(y,visible,lidar,past)
        b,v=y.shape[:2]
        l=lidar[:,None].expand(-1,v,-1,-1,-1)
        seen=(lidar[:,:1]>0).float()[:,None]*valid
        features=torch.cat((y*valid,ctx,l*valid,seen,mass,valid),2)
        gain=self.pose(features.flatten(0,1)).unflatten(0,(b,v)).sigmoid()
        # Linearize the projected feature at +/- one degree. Use only the
        # intersection of visible cells and compare to already warped observations.
        step=torch.zeros_like(coarse)
        step[...,3]=math.pi/180.
        plus,mp=self.sample(images,coarse+step)
        minus,mm=self.sample(images,coarse-step)
        slope=(plus-minus)*.5
        support=past[:,None,-1:].clamp(0,1)
        reference=past[:,None,5:21]/support.clamp_min(.15)
        old_lidar=past[:,None,21:26]/support.clamp_min(.15)
        agree=(-4*(l-old_lidar).abs().mean(2,keepdim=True)).exp()
        weight=valid*mp*mm*support*mass*agree*(.25+.75*seen)
        residual=reference-y
        den=slope.square().mean(2,keepdim=True)
        num=(residual*slope).mean(2,keepdim=True)
        # Downweight moving content and individual texture outliers.
        weight=weight/(residual.square().mean(2,keepdim=True)+den+.0001).sqrt()
        robust=(num.abs()/(den+1.e-6)).clamp_min(1.5)
        reduce=lambda t:t.sum((-1,-2))
        strength=reduce(weight*den)
        shift=reduce(weight*num*1.5/robust)/strength.clamp_min(.0001)
        agreement=reduce(weight*num).abs()/reduce(weight*num.abs()).clamp_min(.0001)
        enough=(reduce(seen)>=4)&(reduce(mass)>=4)&(strength>.008)&(agreement>.2)
        # No correction below the noise floor. No regression of unobservable extrinsics.
        change=(shift.abs()-.10).clamp(0,1.4)*shift.sign()*gain
        active=enough&(change.abs()>.01)
        return coarse+step*torch.where(active,change,0.),active

    def refine(self,g,cam):
        # Never perturb presence, directed edges or shared latent features with the map
        # read. Keep lane endpoints pinned. Translate the two boundaries together.
        with torch.autocast(device_type=g['center'].device.type,enabled=False):
            c=g['center'].detach().float()
            tangent=F.normalize(torch.gradient(c,dim=2)[0],dim=-1,eps=.01)
            normal=torch.stack((-tangent[...,1],tangent[...,0]),-1)
            uv=torch.stack((c[...,1]/16.,(c[...,0]-10.)/18.),-1)
            grid=torch.cat((cam['delta'],cam['past'][:,:5],cam['mass'].sum(1).clamp(0,1),
                            cam['past'][:,-1:].clamp(0,1)),1)
            local=F.grid_sample(grid,uv,align_corners=False).permute(0,2,3,1)
            direction=F.normalize(local[...,49:51],dim=-1,eps=.01)
            alignment=(direction*tangent).sum(-1).clamp(0,1)
            hist=local[...,48].clamp(0,1)
            support=local[...,-1]*local[...,-2]*alignment*hist.sqrt().detach()
            raw=self.lateral(torch.cat((local[...,:53],tangent),-1))
            coeff=raw[...,0].tanh()*raw[...,1].sigmoid()
            idx=torch.linspace(0,1,c.shape[2],device=c.device)
            taper=(4*idx*(1-idx)).clamp(0,1)
            amount=.12*taper*support*coeff
            delta=amount.unsqueeze(-1)*normal
            return dict(g,**{k:g[k].float()+delta for k in ('center','left','right')})


def connection_geometry(g,y):
    # Labels are used only for training. Give matched connected lanes close to
    # the recognition boundary an extra smooth gradient without rewarding new links.
    truth=y['lane_geometry'][:,:,0].float()
    p=g['center'].float()
    distance=torch.linalg.vector_norm(p[:,:,None]-truth[:,None],dim=-1).mean(-1)
    counts=y['lane_count'].tolist()
    links=y['lane_links'][:,1].bool()
    connected=links.any(-1)|links.any(-2)
    solve=(distance.detach()-.75*g['presence'].detach().float().sigmoid()[:,:,None]).cpu().numpy()
    errors=[]
    for i,n in enumerate(counts):
        if n:
            a,b=linear_sum_assignment(solve[i,:,:n])
            d=distance[i,a,b]
            weight=connected[i,b].float()*(1-(d.detach()-1).abs()/1.25).clamp(0,1)
            errors.append((d*weight).sum()/weight.sum().clamp_min(1.))
    return .025*torch.stack(errors).mean() if errors else p.sum()*0
