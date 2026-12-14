"""Train only local registration. Shift labels are synthetic, no map or object targets required."""
import time
import numpy as np
import torch
from torch.nn import functional as F
from align5k import AlignmentNet,EXTENT,WINDOW,XY,OUT,read,atomic_json,save,digest

def train(epochs):
    torch.set_num_threads(8)
    torch.manual_seed(515071)
    meta=read(OUT/'ready.json')
    features=[];bias=[]
    for c in range(50):
        with np.load(OUT/f'cost-{c:02d}.npz') as arrays:
            features.append(arrays['train'])
            bias.append(arrays['jitter'])
    t=torch.tensor(np.concatenate(features)).permute(0,2,3,1).contiguous()
    jitter=torch.tensor(np.concatenate(bias))
    del features
    assert len(t)==meta['frames']==5000
    model=AlignmentNet().to(memory_format=torch.channels_last)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0002)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.00017)
    ids=torch.arange(2*WINDOW+1)[None,:]+EXTENT-WINDOW
    xy=torch.from_numpy(XY.reshape(-1,2))
    def run(batch,shift):
        a=ids-shift[:,0,None];b=ids-shift[:,1,None]
        inp=t[batch[:,None,None],a[:,:,None],b[:,None,:]].permute(0,3,1,2)
        target=shift.float()+jitter[batch]
        d2=(xy[None]-target[:,None,:]).square().sum(2)
        # Discrete translation posterior with soft sub-metre labels plus robust location error.
        label=torch.softmax(-d2/(2*.58**2),1)
        logits=model(inp).flatten(1)
        ce=F.cross_entropy(logits,label)
        err=torch.linalg.vector_norm(logits.softmax(1)@xy-target,dim=1).mean()
        return ce+.12*err,ce,err
    hist=[];start=time.monotonic()
    for ep in range(1,epochs+1):
        sums=torch.zeros(3)
        for batch in torch.randperm(len(t)).split(160):
            shifts=torch.randint(-5,6,(len(batch),2))
            optimizer.zero_grad(set_to_none=True)
            loss,ce,err=run(batch,shifts)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),4.,error_if_nonfinite=True)
            optimizer.step()
            sums+=torch.tensor([loss.item(),ce.item(),err.item()])*len(batch)
        schedule.step()
        loss,ce,err=(sums/len(t)).tolist()
        rec=dict(epoch=ep,loss=loss,ce=ce,err=err,seconds=round(time.monotonic()-start,2))
        hist.append(rec)
        if ep%8==0 or ep in (1,epochs):
            print(rec,flush=True)
            save(OUT/'align.pt',dict(model=model.state_dict(),base=meta,epoch=ep))
        atomic_json(OUT/'progress.json',dict(history=hist,epochs=epochs))
    atomic_json(OUT/'training.json',dict(history=hist,epochs=epochs,params=sum(p.numel() for p in model.parameters()),
                frames=len(t),sha=digest(OUT/'align.pt')))
