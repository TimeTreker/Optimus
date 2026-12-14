"""Fit the road-conditioned residual with paired history/no-history supervision."""
import time
import numpy as np
import torch
import torch.nn.functional as F
from sd5k import WORK,SD,VARIANTS,read,digest,atomic_json,OSM
from sd_temporal_bev import RoadResidual,fixed,D,H
from train_fusion5k import save
from evaluate_memory5k import load_head

def objective(out,y,w):
    positive=y[:,0].clamp_min(0)
    wc=w*(y[:,0]>=0)*(1+.5*positive)
    bce=(F.binary_cross_entropy_with_logits(out[:,0],positive,reduction='none')*wc).sum()/wc.sum().clamp_min(1)
    n=y[:,1];mask=torch.arange(8)[None,:]<n[:,None]
    diff=F.smooth_l1_loss(out[:,1:],y[:,2:],reduction='none',beta=.12).view(-1,8,2)
    geo=(diff.sum(2)*mask).sum(1)/n.clamp_min(1)
    return bce,(geo*w).sum()/(w*(n>0)).sum().clamp_min(1)

def train(epochs):
    torch.manual_seed(155002)
    torch.set_num_threads(6)
    repo=read(SD/'ready.json')
    assert digest(WORK/'feedback.pt')==repo['history_sha'] and repo['osm']==digest(OSM)
    data=[];maps=[];bounds=[0]
    for c in range(50):
        with np.load(WORK/f'train-{c:02d}.npz') as f:
            a=f['a']
            feat=np.load(SD/f'roads-{c:02d}.npy')
            assert len(feat)==len(a)
            data.append(a);maps.append(feat);bounds.extend((bounds[-1]+f['starts'][1:]).tolist())
    assert len(bounds)==5001 and np.min(np.diff(bounds))>0
    a=torch.from_numpy(np.concatenate(data));r=torch.from_numpy(np.concatenate(maps));del data,maps
    x=a[:,:D+H].contiguous();fresh=a[:,-1].bool()
    y=a[:,D+H:D+H+18].contiguous();y0=a[:,D+H+18:-1].contiguous()
    freq=a[y[:,0]>0,24:32].sum(0)
    weight=(freq.max()/freq.clamp_min(1)).sqrt().clamp(1,5)
    weight[repo['meta']['meta']['order'].index('stop_line')]=2
    w=(x[:,24:32]@weight)
    sensor=load_head().requires_grad_(False)
    def frozen(features):
        return torch.cat([fixed(sensor,batch) for batch in features.split(8192)])
    base=frozen(x)
    blank=x.clone();blank[:,D:]=0
    off=frozen(blank)
    # Explicit C/no-history examples use a one-frame guard and never access old proposals.
    # Perturbations come from different local SD lookups. Synthetic evaluation cases stay unseen.
    model=RoadResidual()
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00012)
    n=sum(p.numel() for p in model.parameters())
    print('frames',len(bounds)-1,'examples',len(a),'trainable',n,'frozen BCE/geometry',
          [float(z) for z in objective(base,y,w)],flush=True)
    hist=[];start=time.monotonic()
    for epoch in range(1,epochs+1):
        sums=torch.zeros(2)
        mode=torch.rand(5000)
        # 65% clean history, 20% cold-only, 15% jitter. Draw per frame.
        types=torch.where(mode<.20,VARIANTS.index('only'),torch.where(mode>.85,VARIANTS.index('noise'),0))
        types=torch.repeat_interleave(types,torch.tensor(np.diff(bounds)))
        cold=types==1
        use=(~cold)|fresh
        ids=torch.randperm(len(x));ids=ids[use[ids]]
        for ii in ids.split(6144):
            is_cold=cold[ii,None]
            xi=torch.where(is_cold,blank[ii],x[ii])
            yi=torch.where(is_cold,y0[ii],y[ii])
            bi=torch.where(is_cold,off[ii],base[ii])
            ri=r[ii,types[ii]]
            opt.zero_grad(set_to_none=True)
            out=model(xi,bi,ri)
            cls,geo=objective(out,yi,w[ii])
            loss=cls+1.3*geo
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            sums+=torch.stack([cls.detach(),geo.detach()])*len(ii)
        schedule.step()
        cls,geo=(sums/len(ids)).tolist()
        record=dict(epoch=epoch,loss=cls+1.3*geo,bce=cls,geometry=geo,grad=float(grad),
                    seconds=round(time.monotonic()-start,2))
        hist.append(record)
        if epoch%10==0 or epoch in (1,epochs):
            print(record,flush=True)
            save(SD/'roads.pt',dict(model=model.state_dict(),history_sha=repo['history_sha'],
               manifest=repo['meta']['meta']['manifest'],epoch=epoch,osm=repo['osm']))
        atomic_json(SD/'progress.json',dict(history=hist,frames=5000,epochs=epochs))
    with torch.no_grad():
        mask=torch.zeros_like(r[:1024,0])
        assert torch.equal(model(x[:1024],base[:1024],mask),base[:1024])
        assert model.road[0].weight.grad.norm()>0
    atomic_json(SD/'training.json',dict(history=hist,frames=5000,epochs=epochs,params=n,
               candidates=len(x),sha=digest(SD/'roads.pt')))
