"""V1.15 loss. Never pass a supervision packet into the network."""
from functools import lru_cache
from pathlib import Path
import io
import numpy as np
import torch
from torch.nn import functional as F
from acs_v113_loss import verified
from acs_v110 import grid,cells
from acs_v114 import pool
from acs_v114_loss import region
from acs_v115 import cross
from acs_staged import ROOT,read,digest

WEIGHTS=dict(occupancy=.75,hard=.42,obstacle=.78,low=.34,height=.50,
             edge=.55,precision=.26,coverage=.68,anchor=.12)


@lru_cache(None)
def catalog():
    raw=(ROOT/'protect/index.json').read_bytes()
    assert digest(raw)==read(ROOT/'web/protection.json')['index']
    return read(ROOT/'protect/index.json')


@lru_cache(48)
def protection(tag,sha):
    e=catalog()[tag]
    assert e['sha']==sha and e['group'] in (1,2,3,4)
    raw=(ROOT/'protect'/(tag+'.npz')).read_bytes()
    assert digest(raw)==e['checksum']
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        return z['frames'],torch.from_numpy(z['data'])


def weights(entry,raw,out,labels):
    frames,cached=protection(entry['tag'],entry['sha'])
    idx=[f.index for f in raw[0]]
    assert np.array_equal(frames[idx],[f.frame for f in raw[0]])
    sample=cached[idx].to(out['road'].device)
    semantic=sample[:,0]
    factor=sample[:,1].float()*.01
    roi,road,edge,_=labels['maps'].to(semantic.device).bool().unbind(-1)
    state=labels['state'][:,0].to(semantic.device)
    # Measurements can only increase protection. Unknown labels stay ignored.
    evidence=out['near_rise']|(out['road']>0)|(out['original_chart'][...,1]>0)
    near=pool(evidence.float(),7)>0
    keep=(semantic>0)|road|edge|(roi&(state==1))|(state==2)
    eligible=out['flat']&~near&~keep
    w=torch.where(eligible,factor,1.)
    assert not ((w!=1)&keep).any()
    return w,semantic


def supervise(entry,raw,out,labels,uniform=False,protection_map=None):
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
    w,semantic=protection_map if protection_map is not None else weights(entry,raw,out,labels)
    if uniform:w=torch.ones_like(w)
    # Every positive has full weight, including relabelled low returns.
    w=torch.where(state==2,1.,w)
    assert not ((w<1)&((semantic>0)|road|edge|(state==2))).any()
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
               obstacle=mean(F.softplus(1-score),pos&out['flat']&was,12),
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
    p=out['raw_edge'].sigmoid()
    gap=1-cross(p*core)
    run=cells(F.avg_pool2d(grid((gap*core*edge)[...,None]),5,1,2))[...,0]
    terms['coverage']=mean(gap*(1+3*run),core&edge)
    terms['anchor']=mean((out['original_chart'][...,1]-edge_z).abs(),core&pred_edge&matched)
    counts={k:int(m.sum()) for k,m in dict(valid=valid,high=high,low=low,flat=flat,hard=hard,
            focus_neg=neg&focus,rim_neg=neg&rim,far_neg=neg&core&~(focus|rim),pos=pos,
            promoted=out['promote']&core,rejected=out['reject']&core,
            full_road=neg&((semantic==4)|road),full_sidewalk=neg&(semantic==1),
            full_shoulder=neg&(semantic==2),discount=neg&(w<1),negative=neg,
            protected_discount=neg&(w<1)&((semantic>0)|road|edge)).items()}
    return sum(WEIGHTS[k]*v for k,v in terms.items()),terms,counts
