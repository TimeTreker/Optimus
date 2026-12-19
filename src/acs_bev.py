"""ACS-BEV E4/E6. A synchronous, source-separated feature memory for joint mapping."""
import torch
from torch import nn
from torch.nn import functional as F

from acs_points import Points, point_batch
from bev_policy import plane
from learned_camera_lift import IMAGE_TOKENS
from metis_joint import Joint

C = 16
V = 5
STATE = V*(C+2)


def inputs(x, clip, a, b):
    device = x['step'].device
    xyz, cell = point_batch(clip,range(a,b),device)
    # All five acquisitions in this benchmark coincide. Reject discontinuities.
    times = [round(r['sim_time_s']*1e6) for r in clip.rows[max(0,a-1):b]]
    if not a:
        times.insert(0,times[0])
    dt = [t-s for s,t in zip(times,times[1:])]
    reset = a in getattr(clip,'reset',())
    if reset:
        dt[0] = 0
        x['step'][0].zero_()
    assert all(0<d<=350000 or (i==0 and (not a or reset) and d==0) for i,d in enumerate(dt))
    x.update(points=xyz,cell=cell,interval_us=torch.tensor(dt,device=device))
    return x


def masked_weights(score, valid, dim):
    # Invalid rows have exactly zero mass, including in mixed precision.
    w = score.float().masked_fill(~valid,-1.e9).softmax(dim)*valid
    return w/w.sum(dim,keepdim=True).clamp_min(1.e-8)


def age_and_warp(encoder, state, motion, delta, ttl):
    # State per source = feature, commitment confidence, age in microseconds.
    # Expire before warping. Use the oldest contributing age,
    # not an interpolated timestamp. Age is exact on static grids, approximate at edges.
    ok = motion.isfinite().all(-1)
    grid = encoder.motion_grid(torch.where(ok[:,None],motion,0.))
    f,s,age = state.split((C,1,1),2)
    age = age+delta.float()
    keep = (age<=ttl)&(s>0)&(delta>=0)&ok[:,None,None,None,None]
    s = s*keep*(.94**(delta.float()/100000))
    # Use bilinear interpolation for spatial features and a conservative
    # upper bound for age over contributors. Never rejuvenate neighbouring cells.
    xy = ((grid[0]+1)*16-.5).flip(-1)
    base = xy.floor()
    index = (base[:,:,None]+xy.new_tensor([[0,0],[0,1],[1,0],[1,1]])).long()
    inside = ((index>=0)&(index<32)).all(-1)
    contributing = ((xy[:,:,None]-index).abs()<1.-1.e-5).all(-1)&inside
    flat = (32*index[...,0]+index[...,1]).clamp(0,1023)
    old_age = (age*keep).flatten(-2)[...,flat]
    upper = (old_age*contributing).amax(-1)
    src = torch.cat((f*s,s),2).flatten(1,2)
    aligned = F.grid_sample(src,grid,align_corners=False).unflatten(1,(V,C+1))
    val,weight = aligned.split((C,1),2)
    weight = weight*(weight>.02)*(grid.abs()<=1).all(-1)[:,None,None]
    return val/weight.clamp_min(.02)*(weight>0),weight,upper*(weight>0)


class SourceMap(nn.Module):
    def __init__(self):
        super().__init__()
        self.points = Points()
        self.project = nn.Linear(64,C*2)
        self.pillar = nn.Conv2d(32,C*2,1)
        self.q = nn.Conv2d(C+2+2*V,C,1)
        self.id = nn.Parameter(torch.randn(1,V,C,1,1)*.02)
        self.reliability = nn.Sequential(nn.Conv2d(C*2+3,24,1),nn.SiLU(),nn.Conv2d(24,2,1))
        self.emit = nn.Sequential(nn.Conv2d(C*2+V*2,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,48,1))
        nn.init.normal_(self.emit[-1].weight,std=.002)
        nn.init.zeros_(self.emit[-1].bias)
        x,y = plane(32)
        self.register_buffer('position',torch.stack((x/28,y/16))[None],persistent=False)
        self.register_buffer('xyz',torch.stack([torch.stack((x,y,x*0+h),-1)
                            for h in (0.,.55,1.25,2.1)]),persistent=False)
        self.register_buffer('ttl',torch.tensor([1000000.]*4+[1200000.]).view(1,V,1,1,1))

    def anchors(self,rig,scan):
        # Project in vehicle x-forward / y-right coordinates using the recorded rig.
        rig_ok = rig.isfinite().all(-1)&(rig[...,6]>.2)&(rig[...,6]<3.1)
        p = torch.where(rig_ok[...,None],rig,0.)
        yaw,pitch,roll = p[...,3:6].unbind(-1)
        cy,sy,cp,sp = yaw.cos(),yaw.sin(),pitch.cos(),pitch.sin()
        f = torch.stack((cy*cp,sy*cp,sp),-1)
        right = torch.stack((-sy,cy,torch.zeros_like(sy)),-1)
        up = torch.linalg.cross(f,right)
        c,s = roll.cos().unsqueeze(-1),roll.sin().unsqueeze(-1)
        basis = torch.stack((right*c+up*s,right*s-up*c,f),-1)
        d = self.xyz.reshape(1,1,-1,3)-p[:,:,None,:3]
        u,v,z = (d@basis).unflatten(2,(4,32,32)).unbind(-1)
        scale = z.clamp_min(.5)*(.5*p[...,6].clamp(.2,3.1)).tan()[:,:,None,None,None]
        uv = torch.stack((u/scale,v/scale*(480/270)),-1)+p[:,:,None,None,None,7:9]
        # No returns: a ground-plane appearance candidate, never a geometry update.
        heights = scan[:,:4]>0
        heights = torch.cat((heights[:,:1]|~heights.any(1,keepdim=True),heights[:,1:]),1)
        good = (z>.5)&(uv.abs()<1.).all(-1)&rig_ok[:,:,None,None,None]&heights[:,None]
        return uv.clamp(-2,2),good

    def advance(self,enc,old,step,dt,kv,valid):
        f,s,age = age_and_warp(enc,old,step,dt,self.ttl)
        age = age/self.ttl
        past = (f*s).sum(1)/s.sum(1).clamp_min(1)
        q = self.q(torch.cat((past,self.position,s.squeeze(2),age.squeeze(2)),1))[:,None]+self.id
        k,v = kv.split(C,2)
        scores = (q.unsqueeze(3)*k).sum(2)/C**.5
        a = masked_weights(scores,valid,2)
        obs = (v*a.unsqueeze(2)).sum(3)
        present = valid.any(2,keepdim=True)
        agree = (scores*a).sum(2,keepdim=True)
        features = torch.cat((f,obs,s,age,agree),2).flatten(0,1)
        gate,rank = self.reliability(features).unflatten(0,(1,V)).split(1,2)
        # No same-frame readback. All five candidates query the same warped state.
        g = torch.where(s>0,gate.sigmoid(),1.)*present
        value = g*obs+(1-g)*f
        weight = g+(1-g)*s
        since = age*self.ttl*(~present)
        state = torch.cat((value,weight,since),2)
        mix = masked_weights(rank+weight.clamp_min(.001).log(),weight>0,1)
        fused = (mix*value).sum(1)
        fresh = (mix*obs).sum(1)
        feature = torch.cat((fresh,fused,weight.squeeze(2),since.squeeze(2)/1.e6),1)
        return state,feature,present.squeeze(2)

    def forward(self,enc,tokens,rig,x,old):
        with torch.autocast(device_type=tokens.device.type,enabled=False):
            n = len(tokens)
            ids = x['back'][:,1]
            features,cloud,seen = self.points(x['points'],x['cell'],n)
            grid,valid = self.anchors(rig.float(),x['lidar'][ids].float())
            planes = self.project(tokens.float()).flatten(0,1).transpose(1,2).unflatten(-1,IMAGE_TOKENS)
            image = F.grid_sample(planes,grid.reshape(n*4,4*32,32,2),align_corners=False)
            image = image.reshape(n,4,2*C,4,32,32)
            lidar = F.pad(self.pillar(cloud)[:,None,:,None],(0,0,0,0,0,3))
            kv = torch.cat((image,lidar),1)
            valid = torch.cat((valid,F.pad(seen[:,None],(0,0,0,0,0,3))),1)
            state = kv.new_zeros(1,V,C+2,32,32) if old is None else old.unflatten(1,(V,C+2))
            outcomes,observed = [],[]
            for i in range(n):
                sl = slice(i,i+1)
                state,feat,mask = self.advance(enc,state,x['step'][sl],x['interval_us'][i],kv[sl],valid[sl])
                outcomes.append(feat)
                observed.append(mask)
            field = torch.cat(outcomes)
            known = field[:,2*C:2*C+V].sum(1,keepdim=True)>0
            return dict(delta=.12*self.emit(field).tanh()*known,memory=state.flatten(1,2),
                        observed=torch.cat(observed),points=features)


class ACS(Joint):
    source_type = SourceMap
    def __init__(self, ssl):
        super().__init__(gated='protected')
        self.scene.encoder.camera_lift.keep_view_context = True
        self.source_map = self.source_type()
        self.source_map.points.distill.requires_grad_(ssl)
        self.ssl = ssl

    def losses(self, out, x, y):
        terms = super().losses(out,x,y)
        if self.ssl and self.training:
            terms['cl'] = .10*self.source_map.points.loss(out['sources']['points'],y['teacher'])
        return terms
