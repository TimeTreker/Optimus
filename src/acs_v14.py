"""ACS-BEV V1.4. Every shared fusion layer sees the same causal multimodal input."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from acs_native import C, H, W, N, U, NativeACS, TICKS, mlp, relative
from acs_native_stream import RIG, VIEWS, TTL
from acs_v12 import ACS12, read_goal

SOURCES = (*VIEWS, 'lidar', 'history', 'speed', 'imu', 'odometry', 'navigation',
           'pose_sigma', 'sd_route', 'null')
D = 64
HEADS = 4


@dataclass(frozen=True)
class LocalPrior:
    """One optional, already ego-aligned packet for this exact read origin."""
    frame: int
    published: int
    sigma: tuple | None = None       # standard deviations x, y, yaw in m, m, rad
    route: torch.Tensor | None = None  # H x W, local corridor probability


def tiles(value, support, h, w):
    """Four quadrant descriptors. Empty tiles are masked, never zero observations."""
    def divide(x):
        return x.reshape(2,h//2,2,w//2,-1).permute(0,2,1,3,4).reshape(4,-1,x.shape[-1])
    v = divide(value.float())
    if support is None:
        return v.mean(1), v.new_ones(4)
    weight = divide(support.reshape(-1,1).float())
    den = weight.sum(1)
    return (v*weight).sum(1)/den.clamp_min(1), den[:,0]/weight.shape[1]


def rig_code(name):
    sensor = RIG[name]
    m = sensor['mount']
    x,y,z = m['xyz_m']
    yaw = math.radians(m.get('yaw_deg',0))
    pitch = math.radians(m.get('pitch_deg',0))
    fov = float(sensor.get('attributes',{}).get('fov',0))
    return [x/5,-y/5,z/5,math.cos(yaw),-math.sin(yaw),pitch,fov/180]


class ReadBlock(nn.Module):
    """Independent routing per layer, head, sample and source patch."""
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(C)
        self.query = nn.Linear(C+16,D)
        self.kv = nn.Linear(D,2*D)
        self.gate = nn.Sequential(nn.Linear(2*D,32),nn.SiLU(),nn.Linear(32,HEADS))
        self.out = nn.Linear(D,C,bias=False)
        self.gain = nn.Parameter(torch.full((C,),.1))

    def forward(self,x,geometry,tokens,valid):
        b,n,_ = x.shape
        q = self.query(torch.cat((self.norm(x),geometry),-1))
        context = q.float().mean(1,keepdim=True).expand_as(tokens)
        logits = self.gate(torch.cat((tokens,context),-1)).float()
        mask = valid[...,None]
        bias = F.logsigmoid(logits).masked_fill(~mask,-torch.inf)
        key,value = self.kv(tokens).chunk(2,-1)
        def heads(z):
            return z.view(b,-1,HEADS,D//HEADS).transpose(1,2)
        z = F.scaled_dot_product_attention(heads(q),heads(key),heads(value),
                  attn_mask=bias.transpose(1,2)[:,:,None,:].contiguous().to(q.dtype))
        z = z.transpose(1,2).reshape(b,n,D)
        return x+self.gain*self.out(z).float(), logits.detach().sigmoid().mean(-1)*valid


class AllInputs(nn.Module):
    def __init__(self):
        super().__init__()
        self.sensor = nn.Linear(U,D)
        self.memory = nn.Linear(C,D)
        self.numeric = mlp(6,D,D)
        self.meta = nn.Linear(13,D)
        self.norm = nn.LayerNorm(D)
        self.kind = nn.Embedding(len(SOURCES),D)
        self.patch = nn.Parameter(torch.randn(4,D)*.02)
        self.blocks = nn.ModuleList(ReadBlock() for _ in range(3))
        # 5 sensors x 4, history x 4, 5 individual packets, SD x 4, null.
        ids = [i for i in range(6) for _ in range(4)]+[6,7,8,9,10]+[11]*4+[12]
        self.register_buffer('ids',torch.tensor(ids),persistent=False)
        self.register_buffer('rig',torch.tensor([rig_code(k) for k in (*VIEWS,'lidar')]),persistent=False)
        self.disabled = frozenset()  # post-encoding ablation, no changes to evidence

    def packet(self,f,before,writer,bank,prior):
        # No iteration over the encoder bank. It can contain later frames from
        # the same training window. Only explicitly published events may be read.
        latest = {}
        for write in f.writes:
            if write.published>f.deadline:
                raise ValueError('future publication')
            for e in write.items:
                if not e.cap<=write.cutoff<=write.published:
                    raise ValueError('invalid capture clock')
                if (f.deadline-e.cap<=TTL[e.source] and
                        (e.source not in latest or e.cap>latest[e.source].cap)):
                    latest[e.source] = e
        vals,coverage,metadata = [],[],[]
        for i in range(5):
            e = latest.get(i)
            if e is None:
                vals.append(self.rig.new_zeros(4,U))
                coverage.append(self.rig.new_zeros(4))
                metadata.append([0.]*5)
                continue
            field = bank[e.index,i][0]
            if i<4:
                a,s = tiles(field,None,32,56)
            else:
                a,s = tiles(field[:,:U],field[:,U],H,W)
            vals.append(a)
            coverage.append(s)
            dx,dy,da = relative(f.pose,e.pose)
            metadata.append([(f.deadline-e.cap)*1.e-6,dx/10,dy/10,math.sin(da),math.cos(da)])
        if before is not None:
            prior_value,stamp = writer.snapshot(before,f)
            history,support = tiles(prior_value,(stamp>=0).any(1),H,W)
            dx,dy,da = relative(before.pose,f.pose)
            lag = (f.deadline-before.published)*1.e-6
            motion = [dx/10,dy/10,math.sin(da),math.cos(da),lag,1.]
        else:
            history = self.rig.new_zeros(4,C)
            support = self.rig.new_zeros(4)
            motion = [0.]*6
        sigma,route,delay = None,None,0.
        if prior is not None:
            if prior.frame!=f.frame or not f.cap<=prior.published<=f.deadline:
                raise ValueError('prior is not for this read')
            sigma,route = prior.sigma,prior.route
            delay = (f.deadline-prior.published)*1.e-6
            if sigma is not None and (len(sigma)!=3 or not all(math.isfinite(x) and x>=0 for x in sigma)):
                raise ValueError('invalid pose uncertainty')
        if route is not None:
            if tuple(route.shape)!=(H,W) or not ((route>=0)&(route<=1)).all():
                raise ValueError('invalid local SD route')
            corridor = tiles(route.to(self.rig.device).reshape(N,1),None,H,W)[0]
        else:
            corridor = self.rig.new_zeros(4,1)
        v,w = f.ego
        dv,ok,ax,ay = f.motion
        numeric = self.rig.new_tensor([[v,dv,ok,0,0,0],[w,ax,ay,0,0,0],motion,list(f.goal),
                        [*(sigma if sigma is not None else (0.,)*3),delay,0,0]])
        flags = self.rig.new_tensor([1,1,before is not None,1,sigma is not None,
                                     *([route is not None]*4),1])
        return (torch.cat(vals),torch.cat(coverage),self.rig.new_tensor(metadata),
                history,support,numeric,flags,corridor)

    def forward(self,x,pos,ages,packets,ego):
        vals,coverage,meta,hist,support,nums,flags,road = map(torch.stack,zip(*packets))
        b = len(x)
        rig = self.rig[None].expand(b,-1,-1)
        meta = torch.cat((meta,rig),-1).repeat_interleave(4,1)
        sensor = self.sensor(vals)+self.meta(torch.cat((meta,coverage[...,None]),-1))
        memory = self.memory(hist)
        goal = read_goal(nums[:,3],ego)
        numbers = torch.cat((nums[:,:3],goal[:,None],nums[:,4:],F.pad(road,(0,5))),1)
        scalar = self.numeric(numbers)
        patch = self.patch.repeat(6,1)
        content = torch.cat((torch.cat((sensor,memory),1)+patch,scalar[:,:5],
                             scalar[:,5:]+self.patch,x.new_zeros(b,1,D)),1)
        tokens = self.norm(content+self.kind(self.ids))
        valid = torch.cat((coverage,support,flags),1)>0
        if self.disabled:
            for name in self.disabled:
                if name=='null':
                    raise ValueError('always keep the abstention key')
                valid = valid & (self.ids!=SOURCES.index(name))
        geometry = torch.cat((pos[None].expand(b,-1,-1),ages),-1)
        gates = []
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                x,g = checkpoint(block,x,geometry,tokens,valid,use_reentrant=False)
            else:
                x,g = block(x,geometry,tokens,valid)
            gates.append(g)
        # Source support and gate diagnostics are not attention importance.
        bins = F.one_hot(self.ids,len(SOURCES)).float()
        counts = valid.float()@bins
        gates = (torch.stack(gates).float()@bins)/counts.clamp_min(1.)
        return x,gates,counts


class SharedPlan(nn.Module):
    """Stage 3 reads shared features. No hard-coded route or IMU injection here."""
    def __init__(self):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(6,C)*.02)
        self.kv = nn.Linear(C,C)
        self.attn = nn.MultiheadAttention(C,8,batch_first=True)
        self.norm = nn.LayerNorm(C)
        self.head = mlp(C,128,2)
    def forward(self,x):
        t = self.kv(x)
        q = self.queries[None].expand(len(x),-1,-1)
        z = self.attn(q,t,t,need_weights=False)[0]
        prediction = self.head(self.norm(q+z)).float()
        return prediction,torch.zeros_like(prediction)  # V1.2 loss adapter only


class ACS14(ACS12):
    """Full resolution sensor ledger plus a separate, learned read path."""
    def __init__(self):
        super().__init__()
        self.fusion = AllInputs()
        self.spatial[0] = nn.Conv2d(C,64,1)
        self.planner = SharedPlan()

    def forward(self,raw,state=None,*,auxiliary=False,priors=None):
        steps,cams,scans,depth = raw
        if priors is None:
            priors = [None]*len(steps)
        images,geometry = self.images(cams)
        bank,points = NativeACS.encode(self,{},scans,depth)
        bank.update(images)
        values,stamps,meta,packets = [],[],[],[]
        for f,prior in zip(steps,priors,strict=True):
            if f.reset:
                state = None
            packets.append(self.fusion.packet(f,state,self.writer,bank,prior))
            for v in f.writes:
                state = self.writer.publish(state,v,bank)
            x,s = self.writer.snapshot(state,f)
            values.append(x)
            stamps.append(s)
            meta.append(dict(deadline=f.deadline,origin=f.pose,frame=f.frame,version=state.version if state else 0,
                             published=state.published if state else None,times=(f.deadline+TICKS).tolist()))
        observed = torch.stack(values)
        stamp = torch.stack(stamps)
        ages = torch.stack([self.writer.ages(f.deadline,s) for f,s in zip(steps,stamps)])
        live = (stamp>=0).any(2)
        active = live.sum(1)>=3
        fresh = (stamp==stamp.new_tensor([f.cap for f in steps])[:,None,None]).any(-1)
        confidence = ((1-ages[...,:5])*ages[...,5:]).amax(2).clamp(0,1)
        ego = observed.new_tensor([(*f.ego,*f.motion) for f in steps])
        fused,gates,support = self.fusion(observed,self.writer.pos,ages,packets,ego)
        # Keep unknown cells unknown. Neither inferred values nor priors are
        # used by writer.publish, now or in a later window.
        x = torch.where(live[...,None],fused,observed)
        field = x.view(-1,H,W,C).movedim(-1,1)
        hidden = self.spatial(field).movedim(1,-1).reshape(-1,N,64)
        xy,car = self.planner(x)
        tile,score = self.lanes(hidden)
        out = dict(xy=xy*active[:,None,None],vehicle=car,ego=ego,available=active,meta=meta,frames=steps,
                   feature=x,stamp=stamp,points=points,state=state,flow=self.writer.flow(x),
                   surface=self.surface(hidden).float(),chart=self.chart(hidden).float(),geometry=geometry,
                   tile=tile,score=score,observed=fresh,history=live&~fresh,confidence=confidence,
                   gates=gates,support=support)
        if auxiliary:
            out['forecast'] = self.forecast(hidden).view(-1,N,6,20).transpose(1,2)
        return out

