"""Calibrate boundary amplitude exclusively on fixed training clips."""
import torch
import numpy as np
from torch.nn import functional as F
from acs_staged import WEB,ROOT,read,save,amp
from acs_v16 import attach
from acs_v12_labels import Stream


def adjusted(base,proposal,scale):
    return base+(proposal-base)*scale


def candidates(ix):
    rows=[]
    for g in ix['groups'][:4]:
        tags=g['tags']
        rows.extend(tags[j] for j in (0,len(tags)//3,2*len(tags)//3,len(tags)-1))
    assert len(set(rows))==16
    return rows


def count(original,proposal,labels,scales):
    a=original['chart'][...,1]
    b=proposal['chart'][...,1]
    maps=labels['maps'].to(a.device).bool()
    valid=labels['valid'][:,0].to(a.device).bool()
    roi=maps[...,0]&valid[:,None]
    y=maps[...,2]&roi
    def touch(x):
        v=x.view(-1,1,200,100).float()
        return torch.maximum(F.max_pool2d(v,(3,1),1,(1,0)),F.max_pool2d(v,(1,3),1,(0,1))).view_as(x)>0
    vals=[]
    for k in scales.split(8):
        pred=(adjusted(a,b,k[:,None,None])>=0)&roi
        z=torch.stack([pred&y,pred|y,pred,pred&touch(y),y&touch(pred),y.expand_as(pred)],0)
        vals.append(z.sum((2,3)))
    return torch.cat(vals,1).cpu().numpy()


@torch.no_grad()
def calibrate(net,head,ix,quick=False):
    data=read(ROOT/'manifest.json')
    train={e['tag']:e for e in data['train']}
    names=candidates(ix)
    assert not set(names)&{e['tag'] for e in data['dev']}
    scales=torch.linspace(0.,1.,41,device='cpu' if quick else 'cuda').square()
    counts=np.zeros((6,len(scales)),dtype='i8')
    frames=0
    for tag in names:
        state=None
        entry=train[tag]
        for start,end,(raw,_,_,_,labels) in Stream(entry,1,hold=-1,drop=False).batches(n=10,learn=False):
            if start>=30:break
            if (ROOT/'yield-request').exists():raise SystemExit(75)
            attach(entry,raw)
            with amp('cpu' if quick else 'cuda'):
                base=net(raw,state)
                proposal=head(base)
            state=base['state']
            counts+=count(base,proposal,labels,scales)
            frames+=end-start
            del base,proposal
            if quick:break
        if quick:break
    tp,union,n,good,match,gt=counts
    iou=tp/union
    precision=good/n
    recall=match/gt
    # Largest allowed correction subject to a training-only precision and IoU budget.
    keep=(iou>=iou[0]-.005)&(precision>=precision[0]-.015)
    k=int(np.flatnonzero(keep)[-1])
    value=float(scales[k])
    d=dict(clip_tags=names,frames=frames,scale=value,index=k,raw_counts=counts.tolist(),scales=scales.tolist(),
           iou=iou.tolist(),precision=precision.tolist(),recall=recall.tolist())
    if not quick:save(WEB/'amplitude.json',d)
    print('TRAIN CALIBRATION',frames,value,iou[[0,k,-1]],precision[[0,k,-1]],recall[[0,k,-1]],flush=True)
    return value
