"""Offline targets. Only current supervision fields are selected, after forward."""
from functools import lru_cache
from pathlib import Path
import torch
from torch.nn import functional as F
from acs_v110 import grid,cells
from acs_v12_loss import depth_pairs
from acs_staged import read
from acs_v110_evidence import current_scan

WEIGHTS=dict(road=1.,edge=.75,continuity=.35,occ=1.0,free=.8,height=.45,
             conflict=.06,divider=.09,depth=.10,reliability=.02)


@lru_cache(48)
def verified(tag,sha):
    record=read(Path('/job/labels')/(tag+'.json'))
    assert record['sha']==sha and record['tag']==tag
    return record['rows']


def supervise(entry,raw,out,labels):
    rows=verified(entry['tag'],entry['sha'])
    device=out['road'].device
    state=labels['state'][:,0].clone()
    height=torch.full_like(state,-1.,dtype=torch.float32)
    for j,f in enumerate(raw[0]):
        r=rows[f.index]
        assert r['i']==f.index and r['frame']==f.frame and r['valid']==bool(labels['valid'][j,0])
        for z in r['cells']:
            k=z['k']
            assert state[j,k].item()==z['old']
            if z.get('raised') or z.get('flat'):
                state[j,k]=z['new']
                if current_scan(f) is not None:
                    height[j,k]=max(0.,z['h'])
            else:
                state[j,k]=0  # unresolved return, no binary target
    state=state.to(device)
    height=height.to(device)
    valid=(labels['valid'][:,0].to(device)&out['available'])[:,None]
    roi,road,edge,divider=labels['maps'].to(device).bool().unbind(-1)
    core=valid&roi
    known=valid&(state>0)
    near=known&roi
    w=known*torch.where(roi,1.,.25)
    def mean(v,m,floor=1):
        return (v*m).sum()/m.sum().clamp_min(floor)
    def bce(k,t):
        return F.binary_cross_entropy_with_logits(out[k],t.float(),reduction='none')
    def dice(k,t,m):
        p=out[k].sigmoid()
        return 1-(2*(p*t*m).sum()+1)/(((p+t.float())*m).sum()+1)
    terms={}
    for k,t,boost in [('road',road,0.),('edge',edge,1.),('divider',divider,8.)]:
        terms[k]=.6*mean(bce(k,t),core*(1+boost*t))+.4*dice(k,t,core)
    p=grid((out['edge'].sigmoid()*core)[...,None])
    cover=torch.maximum(F.max_pool2d(p,(3,1),1,(1,0)),F.max_pool2d(p,(1,3),1,(0,1)))
    miss=(1-cells(cover).squeeze(-1))*edge*core
    streak=cells(F.avg_pool2d(grid(miss[...,None]),5,1,2)).squeeze(-1)
    terms['continuity']=mean(miss*(1+2*streak),core&edge)
    occ=state==2
    free=state==1
    high=(height>=.18)&near
    low=high&(height<.4)
    # Real positive and negative returns have independent normalisers.
    z=bce('occ',occ)
    terms['occ']=(.20*mean(z,w*occ,12*len(w))+.40*mean(z,w*~occ)+.32*dice('occ',occ,near)
                  +.08*mean(z,high.float()+low,8))
    terms['free']=.65*mean(bce('free',free),w*(1+2.*occ))+.35*dice('free',free,near)
    terms['conflict']=mean(out['free'].sigmoid()*out['occ'].sigmoid(),w)
    err=F.smooth_l1_loss(out['height'],height,reduction='none',beta=.12)
    flat=(height>=0)&~high&near
    terms['height']=.65*mean(err,high.float()+low,6)+.35*mean(err,flat,6)
    pairs=depth_pairs(out,raw)
    if pairs is not None:
        geom,d,ok=pairs
        err=geom[:,0]+2.5-d.clamp(.1,60.).log()
        terms['depth']=mean(F.smooth_l1_loss(err,torch.zeros_like(err),reduction='none',beta=.2),ok)
        trust=torch.exp(-err.detach().abs()/.22)
        terms['reliability']=mean(F.binary_cross_entropy_with_logits(geom[:,1],trust,reduction='none'),ok)
    counts={k:int(m.sum()) for k,m in dict(valid=valid,road=core&road,edge=core&edge,occ=occ&near,
            free=free&near,high=high,low=low,flat=flat).items()}
    return sum(WEIGHTS[k]*v for k,v in terms.items()),terms,counts
