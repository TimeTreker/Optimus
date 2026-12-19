"""Per-camera queries into the previous observation map. All coordinates are ego metres."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from bev_policy import plane
from learned_camera_lift import IMAGE_TOKENS, RAW_IMAGE_SIZE


class CameraMapAttention(nn.Module):
    # Memory layout after the existing five directed lane channels:
    # 16 appearance, 5 LiDAR, 1 decayed observation support.
    def __init__(self):
        super().__init__()
        x,y=plane(32)
        self.register_buffer('ground',torch.stack((x,y,torch.zeros_like(x)),-1),persistent=False)
        deg=math.pi/180.
        self.register_buffer('units',torch.tensor([.12,.12,.18,1.5*deg,1.5*deg,deg,3.*deg]),persistent=False)
        self.image=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,16),nn.SiLU())
        self.query=nn.Conv2d(21,16,1)
        self.keys=nn.Conv2d(27,16,1)
        self.values=nn.Conv2d(27,16,1,bias=False)
        self.reject=nn.Conv2d(21,1,1)
        self.integrate=nn.Sequential(nn.Conv2d(16+16+5+1,32,3,padding=1),nn.SiLU(),
                                     nn.Conv2d(32,48,1,bias=False))
        self.pose=nn.Sequential(nn.Conv2d(16+16+5+3,24,3,2,1),nn.SiLU(),
                                nn.Conv2d(24,16,3,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d(4),
                                nn.Flatten(),nn.Linear(256,64),nn.SiLU(),nn.Linear(64,7))
        nn.init.zeros_(self.pose[-1].weight)
        nn.init.zeros_(self.pose[-1].bias)
        nn.init.normal_(self.integrate[-1].weight,std=.003)
        self.register_buffer('distance',torch.tensor([2,1,2,1,0,1,2,1,2]).view(1,1,9,1,1),persistent=False)
        self.read_enabled=True
        self.trace_enabled=False

    def augment(self,rig):
        # One mounting perturbation per camera, fixed over a training window.
        shape=(1,rig.shape[1],7)
        noise=(torch.rand(shape,device=rig.device)*2-1)*self.units
        use=torch.rand((1,rig.shape[1],1),device=rig.device)>.25
        return rig+F.pad(noise*use,(0,2))

    def project(self,rig):
        # Coarse optical rays intersect the ground. Above-ground LiDAR returns veto road samples.
        available=torch.isfinite(rig).all(-1)&(rig[...,6]>.2)&(rig[...,6]<3.1)
        p=torch.where(available[...,None],rig,torch.zeros_like(rig))
        yaw,pitch,roll=p[...,3:6].unbind(-1)
        cy,sy,cp,sp=yaw.cos(),yaw.sin(),pitch.cos(),pitch.sin()
        f=torch.stack((cy*cp,sy*cp,sp),-1)
        right=torch.stack((-sy,cy,torch.zeros_like(sy)),-1)
        up=torch.linalg.cross(f,right)
        c,s=roll.cos().unsqueeze(-1),roll.sin().unsqueeze(-1)
        basis=torch.stack((right*c+up*s,right*s-up*c,f),-1)
        xyz=self.ground.reshape(1,1,-1,3)-p[:,:,None,:3]
        u,v,z=(xyz@basis).unflatten(2,(32,32)).unbind(-1)
        scale=z.clamp_min(.5)*(.5*p[:,:,6].clamp(.2,3.1)).tan()[:,:,None,None]
        uv=torch.stack((u/scale,(v/scale)*(RAW_IMAGE_SIZE[0]/RAW_IMAGE_SIZE[1])),-1)
        uv=uv+p[:,:,None,None,7:9]
        mask=available[:,:,None,None]&(z>.5)&(uv.abs()<1).all(-1)
        return uv.clamp(-2,2),mask[:,:,None].float()

    def image_planes(self,tokens):
        return self.image(tokens).permute(0,1,3,2).unflatten(-1,IMAGE_TOKENS)

    def sample(self,images,rig):
        grid,mask=self.project(rig)
        b,v=images.shape[:2]
        y=F.grid_sample(images.flatten(0,1),grid.flatten(0,1),align_corners=False)
        return y.unflatten(0,(b,v))*mask,mask

    def stream(self,enc,appearance,visible,lidar,step,previous):
        # Commit current projected observations only. No aligned readout, SD, fused lanes or
        # estimated camera correction is fed back as evidence.
        valid=visible.sum(1)
        pooled=appearance.sum(1)/valid.clamp_min(1)
        low=(lidar[:,:1]>0).float()
        high=(lidar[:,1:4].sum(1,keepdim=True)>0).float()
        seen=(valid>0).float()*(1-high)*(.35+.65*low)
        features=torch.cat((pooled,lidar),1)
        old=features.new_zeros((1,22,32,32)) if previous is None else previous
        history=[]
        for i in range(len(features)):
            motion=step[i:i+1]
            ok=motion.isfinite().all(-1)
            prev=enc.warp_old(old,torch.where(ok[:,None],motion,0.))*ok[:,None,None,None]
            history.append(prev)
            a=seen[i:i+1]
            remaining=(1-a)*.94
            old=torch.cat((a*features[i:i+1],a),1)+remaining*prev
        return torch.cat(history),old

    def attend(self,projected,visible,lidar,past,trace=None):
        b,v=projected.shape[:2]
        old=past[:,5:]
        support=old[:,-1:].clamp(0,1)
        norm=old[:,:-1]/support.clamp_min(.15)
        mem=torch.cat((past[:,:5],norm,support),1)
        lv=lidar[:,None].expand(-1,v,-1,-1,-1)
        qin=torch.cat((projected,lv),2).flatten(0,1)
        q=self.query(qin).unflatten(0,(b,v))
        def local(x):
            return F.unfold(x,3,padding=1).view(b,x.shape[1],9,32,32)
        score=torch.einsum('bvchw,bckhw->bvkhw',q,local(self.keys(mem)))/4.
        # Local LiDAR reflectance and return histograms help disambiguate repeated markings.
        mismatch=(local(norm[:,16:21])-lidar[:,:,None]).abs().mean(1,keepdim=True)
        weight=local(support)
        score=score-.65*self.distance-3.*mismatch+weight.clamp_min(1.e-6).log()
        score=score.masked_fill(weight<.04,-1.e4)
        skip=self.reject(qin).unflatten(0,(b,v))
        probs=torch.cat((score,skip),2).softmax(2)[:,:,:9]
        above=(lidar[:,1:4].sum(1,keepdim=True)>0).float()
        valid=visible*(1-above[:,None])
        probs=probs*valid
        if not self.read_enabled:
            probs=probs*0
        read=torch.einsum('bvkhw,bckhw->bvchw',probs,local(self.values(mem)))
        if trace is not None:
            trace.append((probs,valid))
        return read,probs.sum(2,keepdim=True),valid

    def estimate(self,images,coarse,lidar,past):
        y,visible=self.sample(images,coarse)
        ctx,mass,valid=self.attend(y,visible,lidar,past)
        b,v=y.shape[:2]
        l=lidar[:,None].expand(-1,v,-1,-1,-1)
        seen=(lidar[:,:1]>0).float()[:,None]*valid
        # Do not regress from camera IDs or a nominal rig table. Use spatial correspondence.
        features=torch.cat((y*valid,ctx,l*valid,seen,mass,valid),2)
        delta=self.pose(features.flatten(0,1)).unflatten(0,(b,v)).tanh()
        evidence=(seen.sum((-1,-2))>=4)&(mass.sum((-1,-2))>=4)
        update=delta*evidence*self.units
        return coarse+F.pad(update,(0,2)),evidence

    def forward(self,enc,tokens,coarse,lidar,history,step,previous):
        with torch.autocast(device_type=tokens.device.type,enabled=False):
            images=self.image_planes(tokens.float())
            y,visible=self.sample(images,coarse)
            writes=None
            if hasattr(self,'write_stream'):
                observed,tail,writes=self.write_stream(enc,y,visible,lidar,step,previous,history)
            else:
                observed,tail=self.stream(enc,y,visible,lidar,step,previous)
            past=torch.cat((history,observed),1)
            adjusted,valid=self.estimate(images,coarse,lidar,past)
            current,mask=self.sample(images,adjusted)
            trace=[] if self.trace_enabled and not self.training else None
            read,mass,_=self.attend(current,mask,lidar,past,trace)
            confidence=mass.sum(1).clamp(0,1)
            aligned=torch.cat(((current*mass).sum(1),read.sum(1),lidar*confidence,confidence),1)
            delta=.25*self.integrate(aligned).tanh()*confidence
            return dict(delta=delta,memory=tail,adjusted=adjusted,valid=valid,coarse=coarse,
                        mass=mass,images=images,past=past,trace=trace,writes=writes)
