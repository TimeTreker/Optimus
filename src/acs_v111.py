"""V1.11. Train only the local obstacle and boundary additions on the locked V1.10."""
from pathlib import Path
from hashlib import sha256
import torch
from torch import nn
from torch.nn import functional as F
from acs_v110 import load_model as load_base,grid,cells,pillars

FIXED=Path('/v110/groups/locked-004.pt')
RATE=6.e-4
WEIGHTS=dict(raised=1.,surface=.55,edge=.85,continuity=1.25)


def pool(a,k):
    return F.avg_pool2d(a,k,stride=1,padding=k//2,divisor_override=1)


def relief(geo):
    """Leave out the centre and its immediate neighbours. Two-pass annular fit.
    All samples belong to one delivered scan. Only the low returns enter the fit.
    """
    q=grid(geo).float()
    mask,lo,hi=q[:,0:1],q[:,2:3],q[:,3:4]
    spread=(hi-lo).clamp(0,2)
    def ring(a):return pool(a,13)-pool(a,3)
    # Use low returns to approximate the surrounding ground, downweight high objects.
    eligible=mask*(lo.abs()<1.8)
    cnt=ring(eligible).clamp_min(0.)
    avg=ring(eligible*lo)/cnt.clamp_min(1)
    robust=eligible*(((lo-avg).abs()<.25)|(cnt<4))
    vals=ring(torch.cat([robust,lo*robust,lo.square()*robust],1))
    n,s,s2=vals.split(1,1)
    base=s/n.clamp_min(1.)
    sd=(s2/n.clamp_min(1.)-base.square()).clamp_min(0).sqrt()
    conf=(n/12).clamp(0,1)*mask
    height=torch.where(n>=5,hi-base,spread)*mask
    support=(height>=.16)*mask
    hi_count=pool(support,5)
    # No padding of missing cells as zero-height returns.
    metric=torch.cat([height.clamp(-1,2),sd*mask,spread,conf,
                      (hi_count/5).clamp(0,2)*mask,(lo-base).clamp(-1,2)*mask],1)
    genuine=((height>=.18)&(n>=5)&(sd<.32))|(spread>=.23)
    gate=genuine&((hi_count>=2)|(q[:,1:2]>=1.05)|(height>.45))&(mask>0)
    flat=(n>=12)&(sd<.115)&(height.abs()<=.12)&(spread<=.12)&(mask>0)
    return cells(metric),cells(gate)[...,0],cells(flat)[...,0]


def edge_hint(road):
    p=grid(road[...,None]).sigmoid()
    high=F.max_pool2d(p,3,1,1)
    low=-F.max_pool2d(-p,3,1,1)
    return cells(torch.cat([high,low,high-low,F.avg_pool2d(p,5,1,2,count_include_pad=False)],1))


def block(k):
    return nn.Sequential(nn.Linear(k,32),nn.LayerNorm(32),nn.SiLU(),nn.Linear(32,20),nn.SiLU())


class Additions(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,16),nn.SiLU())
        self.detail=block(16+12+6+10)
        self.obstacle=nn.Sequential(nn.Linear(20+6,24),nn.SiLU(),nn.Linear(24,1))
        self.line=nn.Sequential(nn.Conv2d(20+4,24,3,padding=1),nn.SiLU(),
                    nn.Conv2d(24,16,3,dilation=2,padding=2),nn.SiLU(),nn.Conv2d(16,1,1))
        nn.init.constant_(self.line[-1].bias,-1.)
        nn.init.constant_(self.obstacle[-1].bias,-1.5)

    def forward(self,out):
        geo,_=pillars(out['frames'],out['points'],out['feature'])
        metric,gate,flat=relief(geo)
        old=out['surface'].float()
        chart=out['chart'].float()
        hints=torch.cat([old/5,chart/5,out['confidence'][...,None],out['observed'][...,None].float(),
                         out['history'][...,None].float()],-1)
        x=self.context(out['feature'])
        mid=self.detail(torch.cat([x,geo,metric,hints],-1))
        score=self.obstacle(torch.cat([mid,metric],-1)).squeeze(-1).float()
        # A raised return may promote a missed obstacle, never silently release one.
        # The region of interest is the *prediction* with a margin at the road edge.
        hint=edge_hint(chart[...,0])
        allowed=gate&(hint[...,0]>.35)
        other=old[...,[0,1,3]].amax(-1)
        candidate=torch.maximum(old[...,2],other+score)
        raised=torch.where(allowed, candidate,old[...,2])
        surface=torch.stack([old[...,0],old[...,1],raised,old[...,3]],-1)
        # Only bridge gaps, cannot erase existing boundary pixels.
        amount=cells(self.line(grid(torch.cat([mid,hint],-1)))).squeeze(-1).float()
        edge=chart[...,1]+F.softplus(amount).clamp_max(8)
        area=torch.stack([chart[...,0],edge,chart[...,2]],-1)
        return dict(surface=surface,chart=area,score=score,flat=flat,eligible=gate,
                    support=geo[...,0]>0,allowed=allowed,edge=edge)


def losses(pred,labels,available):
    device=available.device
    state=labels['state'][:,0].to(device,non_blocking=True)
    maps=labels['maps'].to(device,non_blocking=True).bool()
    core=maps[...,0]&available[:,None]&labels['valid'][:,0].to(device,non_blocking=True)[:,None]
    road=maps[...,1]
    occ=state==2
    valid=core&(state>0)&pred['support']
    ambiguous=valid&occ&pred['flat']
    good=valid&~ambiguous
    z=pred['score']
    # Local contradictions have zero supervision. Never relabel them as free.
    pos=good&occ&pred['eligible']
    neg=good&~occ
    def mean(a,w,floor=1.):
        return (a*w).sum()/w.sum().clamp_min(floor)
    def dice(p,t,v):
        return 1.-(2*(p*t*v).sum()+1)/(((p+t)*v).sum()+1)
    weight=(1.+5*road.float())*(1.+(state==1).float())
    bce=F.binary_cross_entropy_with_logits(z,occ.float(),reduction='none')
    raised=mean(bce,weight*(good&pred['eligible']),16.)
    surface=.4*mean(bce,weight*pos,30.)+.6*mean(bce,weight*neg,30.)
    y=maps[...,2].float()
    e=pred['edge']
    prob=e.sigmoid()
    edge=.6*mean(F.binary_cross_entropy_with_logits(e,y,reduction='none'),core*(1.+.9*y))+.4*dice(prob,y,core)
    # On the 40 cm lattice a diagonal is > 50 cm away. The cross excludes it.
    p=grid((prob*core)[...,None])
    cover=torch.maximum(F.max_pool2d(p,(3,1),1,(1,0)),F.max_pool2d(p,(1,3),1,(0,1)))
    misses=(1.-cells(cover).squeeze(-1))*y*core
    streak=cells(F.avg_pool2d(grid(misses[...,None]),5,1,2)).squeeze(-1)
    continuity=mean(misses*(1+2*streak),y*core)
    terms=dict(raised=raised,surface=surface,edge=edge,continuity=continuity)
    stats=dict(road_occ=(valid&occ&road).sum(),suppressed=(ambiguous&road).sum(),
               raised_road=(pos&road).sum(),raised_all=pos.sum(),offered=pred['allowed'].sum())
    return sum(WEIGHTS[k]*v for k,v in terms.items()),terms,stats


def setup(device):
    trunk,steps,n=load_base(FIXED,device)
    assert n==40000 and steps==2033
    trunk.requires_grad_(False).eval()
    torch.manual_seed(1111701)
    return trunk,Additions().to(device)


def load_model(path,device='cpu'):
    trunk,head=setup(device)
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['progress']['scheme']=='V1.11' and ck['source']['locked_sha']==sha256(FIXED.read_bytes()).hexdigest()
    head.load_state_dict(ck['head'],strict=True)
    return trunk,head.eval(),ck['progress']
