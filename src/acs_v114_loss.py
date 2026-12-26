"""V1.14 current-frame targets. No road or freespace label is an input to inference."""
import torch
from torch.nn import functional as F
from acs_v113_loss import verified
from acs_v110 import grid,cells
from acs_v114 import pool

WEIGHTS=dict(occupancy=.75,hard=.65,obstacle=.42,low=.34,height=.50,
             edge=.65,precision=.48,coverage=.28,anchor=.035)


def region(road,free,edge,core):
    focus=core&(road|free)
    coords=torch.arange(-3,4,device=road.device)
    disk=((coords[:,None]**2+coords**2)<=9).float()
    near=F.conv2d(grid(focus[...,None].float()),disk[None,None],padding=3)
    rim=core&~focus&(edge|(cells(near)[...,0]>0))
    return focus,rim


def negative_weights(focus,rim,core):
    return torch.where(focus,1.,torch.where(rim,.65,torch.where(core,.20,.08)))


def cross(p):
    g=grid(p[...,None].float())
    return cells(torch.maximum(F.max_pool2d(g,(3,1),1,(1,0)),F.max_pool2d(g,(1,3),1,(0,1))))[...,0]


def supervise(entry,raw,out,labels,uniform=False):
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
                height[j,k]=max(0.,z['h'])
            else:state[j,k]=0
    state=state.to(device)
    height=height.to(device)
    valid=(labels['valid'][:,0].to(device)&out['available'])[:,None]
    roi,road,edge,_=labels['maps'].to(device).bool().unbind(-1)
    core=valid&roi
    known=valid&(state>0)
    focus,rim=region(road,state==1,edge,core)
    w=torch.where(core,1.,.08) if uniform else negative_weights(focus,rim,core)
    pos=known&(state==2)
    neg=known&~pos
    supported=out['seen']&known&roi
    high=(height>=.18)&supported
    low=high&(height<.4)
    flat=(height>=0)&~high&supported
    was=out['original']==2
    def mean(v,m,floor=1):
        return (v*m).sum()/m.sum().clamp_min(floor)
    score=out['occ']
    pnl=F.softplus(score)
    miss=F.softplus(-score)
    # All positives retain their weight even when well outside the road.
    # Normalise hard negatives by number of opportunities, not by zone.
    def balanced(v,m,factor,floor):
        return (v*m*factor).sum()/m.sum().clamp_min(floor)
    hard=neg&was&out['flat']
    terms=dict(occupancy=balanced(pnl,neg,w,64)+.38*mean(miss,pos,64),
               hard=balanced(pnl,hard,w,16),
               obstacle=mean(miss,pos&out['flat']&was,12),
               low=mean(miss,high.float()+3*low,4))
    err=F.smooth_l1_loss(out['height'],height,reduction='none',beta=.08)
    terms['height']=.75*mean(err,high.float()+2*low,6)+.25*mean(err,flat,8)
    # Calibrate the score and charge boundary mass beyond a 0.5 m match.
    # Protect matched contours with a separate coverage loss.
    edge_z=out['boundary_score']
    edge_bce=F.binary_cross_entropy_with_logits(edge_z,edge.float(),reduction='none')
    pred_edge=out['original_chart'][...,1]>=0
    matched=cross(edge&core)>0
    terms['edge']=mean(edge_bce,core*(1.+2*pred_edge.float()))
    terms['precision']=mean(F.softplus(edge_z),core&pred_edge&~matched,64)
    p=out['edge'].sigmoid()
    terms['coverage']=mean(1-cross(p*core),core&edge)
    terms['anchor']=mean((out['original_chart'][...,1]-edge_z).abs(),core&pred_edge&matched)
    counts={k:int(m.sum()) for k,m in dict(valid=valid,high=high,low=low,flat=flat,hard=hard,
            focus_neg=neg&focus,rim_neg=neg&rim,far_neg=neg&core&~(focus|rim),pos=pos,
            promoted=out['promote']&core,rejected=out['reject']&core).items()}
    return sum(WEIGHTS[k]*v for k,v in terms.items()),terms,counts
