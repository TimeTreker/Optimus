"""Fit the explicit map readout, comparing empty vs causal input on identical weights."""
from pathlib import Path
import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F
from memory5k_inputs import WORK,ROOT,CKPT,read,atomic_json,digest,weights,KINDS,load_clip
from build_memory5k import build
from temporal_map_feedback import MapReadout,TemporalBEVWithMap,candidates,read_map,D,H
from local_map_memory import MapMemory, LocalMap,costs,vertices
from train_fusion5k import save

def test():
    torch.set_num_threads(2)
    p=np.array([[[1.,0.],[2.,0.],[2.,1.],[1.,1.]],[[1.,1.],[0.,0.],[0.,1.],[2.,1.]]])
    d,perm=costs(p,np.roll(p[:,::-1],1,axis=1),True)
    assert d.shape==(2,2) and d.diagonal().max()==0 and perm.shape==(2,2,4)
    k='traffic_control_signal'
    m=MapMemory({k:.95})
    g=LocalMap().graph()
    direct=dict(kind=k,points=[[6.,1.]],geometry='Point',score=.99,cell=[24,29])
    first=m.update(m.read([0,0,0,0]),[direct],g)
    prior=m.read([.1,1.,0.,np.pi/12])
    assert np.allclose(vertices(prior.elements[0])[0],[5*np.cos(np.pi/12)+np.sin(np.pi/12),np.cos(np.pi/12)-5*np.sin(np.pi/12)])
    assert first.elements[0]['points']==[[6.,1.]]
    try:m.update(prior,prior.elements,g)
    except ValueError:pass
    else:raise AssertionError('self-reinforcement')
    for _ in range(18):m.update(m.read([.1,0,0,0]),[],g)
    assert not m.state.elements
    m.update(m.read([0,0,0,0]),[direct],g)
    assert not m.read([.1,0,0,1.5]).elements
    m.update(m.read([0,0,0,0]),[direct],g)
    assert not m.read([0,0,0,0]).elements
    for a in range(2):
        fake=[dict(direct,points=[[6.+a*.2,1.]])]
        result=m.update(m.read([.1,0,0,0]),fake,g)
    assert result.elements[0]['support']==2 and 6<result.elements[0]['points'][0][0]<6.2
    feat=np.zeros((24,64,56),'f4');score=np.zeros((8,64,56),'f4')
    _,n,x,p=candidates([],m.read([.1,0,0,0]),feat,score,KINDS)
    assert x.shape==(2,D+H) and n==1 and x[1,-1]==1 and x[0,-1]==0
    x=torch.from_numpy(x);mod=MapReadout()
    logits,delta=mod(x);(logits.sum()+delta.sum()).backward()
    assert mod.history[0].weight.grad.norm()>0
    print('PASS order, rotation/translation, expiry, reset, no self-refresh, smoothing, historical proposal and gradient')
    if (WORK/'raw-00.json.gz').exists():
        import build_memory5k as b
        b.data=b.Frames('cpu');b.meta=dict(cuts=weights(CKPT)['thresholds'],order=KINDS)
        b.steps,b.features,b.scores=(np.load(WORK/(k+'.npy'),mmap_mode='r') for k in ('steps','features','scores'))
        print('first clip sanity',b.build_clip(0))

def objective(model,data,weight):
    x=data[:,:D+H]
    enabled,blank=data[:,D+H:D+H+18],data[:,D+H+18:-1]
    fresh=data[:,-1].bool()
    # Same direct proposals in both paths. No history-generated candidates in the empty path.
    nohist=x[fresh].clone()
    nohist[:,D:]=0
    inputs=torch.cat((x,nohist))
    y=torch.cat((enabled,blank[fresh]))
    logit,delta=model(inputs)
    w=inputs[:,24:32]@weight
    yscore=y[:,0].clamp_min(0)
    wc=w*(y[:,0]>=0)*(1+.5*yscore)
    bce=(F.binary_cross_entropy_with_logits(logit,yscore,reduction='none')*wc).sum()/wc.sum().clamp_min(1)
    n=y[:,1];mask=torch.arange(8)[None,:]<n[:,None]
    true=y[:,2:].reshape(-1,8,2)
    scale=w*(n>0)
    dist=(F.smooth_l1_loss(delta,true,reduction='none',beta=.12).sum(2)*mask).sum(1)/n.clamp_min(1)
    geo=(dist*scale).sum()/scale.sum().clamp_min(1)
    return bce,geo

def train(args):
    torch.set_num_threads(6)
    torch.manual_seed(151717)
    ready=read(WORK/'ready.json')
    assert ready['meta']['manifest']==digest(ROOT/'samples.json')
    assert ready['meta']['checkpoint']==digest(CKPT)
    chunks=[];bound=[0]
    for i in range(50):
        with np.load(WORK/f'train-{i:02d}.npz') as z:
            assert len(z['starts'])==101 and z['starts'][-1]==len(z['a'])
            chunks.append(z['a'])
            bound.extend((bound[-1]+z['starts'][1:]).tolist())
    assert len(bound)==5001 and np.all(np.diff(bound)>0)
    data=torch.from_numpy(np.concatenate(chunks));del chunks
    direct_class=((data[:,D+H+18]>=0)&data[:,-1].bool()).numpy().astype('i4')
    assert np.min(np.add.reduceat(direct_class,bound[:-1]))>=1
    y=data[:,D+H]
    freq=data[y>0,24:32].sum(0)
    weight=(freq.max()/freq.clamp_min(1)).sqrt().clamp(1,5)
    weight[ready['meta']['order'].index('stop_line')]=2
    model=MapReadout()
    initial=model.history[0].weight.detach().clone()
    print('rows',len(data),'frames',len(bound)-1,'positives',freq.tolist(),'weight',weight.tolist(),flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0002)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=.00010)
    hist=[];start=time.monotonic()
    for epoch in range(1,args.epochs+1):
        model.train();sums=torch.zeros(2)
        for it,indices in enumerate(torch.randperm(len(data)).split(4096)):
            optimizer.zero_grad(set_to_none=True)
            cls,geo=objective(model,data[indices],weight)
            loss=cls+1.3*geo
            loss.backward()
            if it==0:
                grad=float(model.history[0].weight.grad.norm())
                assert grad>0 and np.isfinite(grad)
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
            optimizer.step()
            sums+=torch.stack([cls.detach(),geo.detach()])*len(indices)
        schedule.step()
        cls,geo=(sums/len(data)).tolist()
        record=dict(epoch=epoch,loss=cls+1.3*geo,confidence=cls,geometry=geo,gradient=grad,
                    history_change=float((model.history[0].weight.detach()-initial).abs().mean()),
                    elapsed=round(time.monotonic()-start,2))
        hist.append(record)
        if epoch%5==0 or epoch in (1,args.epochs):
            print(record,flush=True)
            save(WORK/'feedback.pt',dict(model=model.state_dict(),base=ready['meta'],epoch=epoch,loss=record['loss']))
        atomic_json(WORK/'progress.json',dict(history=hist,frames=5000,epochs=args.epochs))
    assert hist[-1]['history_change']>0
    atomic_json(WORK/'training.json',dict(history=hist,frames=5000,epochs=args.epochs,
                parameters=sum(p.numel() for p in model.parameters()),candidates=len(data),
                empty_frames=int((np.diff(bound)==0).sum()),checkpoint=digest(WORK/'feedback.pt')))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage')
    parser.add_argument('--epochs',type=int,default=60)
    args=parser.parse_args()
    if args.stage=='build':build()
    elif args.stage=='train':train(args)
    elif args.stage=='test':test()
    elif args.stage=='evaluate':
        from evaluate_memory5k import evaluate
        evaluate()
    else:raise ValueError(args.stage)
