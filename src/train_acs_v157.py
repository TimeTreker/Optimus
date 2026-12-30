"""Stagewise sensor-to-trajectory optimization. No route-specific parameters."""
import time,sys
import numpy as np
import torch
import cv2
from torch.nn import functional as F
from acs_v153 import ARCH
from acs_native import Snapshot
from data_acs_v157 import BASE,OUT,WEB,WINDOW,burst,schedule
from train_acs_v153 import network,depth_loss,atomic
from train_acs_v156 import loss_terms

WEIGHTS=dict(speed=.50,forward=.72,lateral=.78,heading=.22,curvature=.10)
SEED=157


def objective(pred,y,valid):
    terms=loss_terms(pred,y,valid)
    forward=F.smooth_l1_loss(pred[...,0].float(),y[...,0].float(),beta=.25,reduction='none')
    w=y.new_tensor([1.35,2.,1.1,1.,.85,.70])*valid
    terms['forward']=(w*forward).sum()/w.sum().clamp_min(1)
    return terms,sum(terms[k]*v for k,v in WEIGHTS.items())


def batches(rows):
    from concurrent.futures import ThreadPoolExecutor
    from collections import deque
    with ThreadPoolExecutor(max_workers=1) as pool:
        queue=deque()
        def pop():
            row,f=queue.popleft()
            return (*row,f.result())
        for row in rows:
            queue.append((row,pool.submit(burst,row[0],row[1],WINDOW)))
            if len(queue)>2:yield pop()
        while queue:yield pop()


def write(file,obj):
    tmp=file.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(file)


def train(number,device):
    pilot=number==0
    stage='pilot' if pilot else 'round-%02d'%number
    checkpoint=OUT/(stage+'.pt')
    assert not checkpoint.exists()
    source=BASE['v155'] if number<=1 else OUT/('round-%02d.pt'%(number-1))
    net=network(device,path=source).train()
    net.writer.fast=device=='cuda'
    groups={'shared':[], 'planner':[], 'trunk':[]}
    for k,p in net.named_parameters():
        groups[k.split('.')[0] if k.split('.')[0] in ('shared','planner') else 'trunk'].append(p)
    decay=.77**max(0,number-2)
    opt=torch.optim.AdamW([dict(params=groups[k],lr=lr*decay)
                      for k,lr in zip(groups,[1.6e-5,7.e-6,8.e-7])],weight_decay=.01)
    rows=schedule(number)
    size=len(rows)
    carry=None
    expected=None
    steps=[]
    grads={}
    recovery=OUT/(stage+'-resume.pt')
    if recovery.exists() and not pilot:
        cp=torch.load(recovery,map_location='cpu',weights_only=True)
        assert cp['number']==number and cp['size']==size
        net.load_state_dict(cp['model'])
        opt.load_state_dict(cp['opt'])
        steps,expected,grads=cp['steps'],cp['expected'],cp['grads']
        assert [(r['clip'],r['start']) for r in steps]==[(c.e['tag'],i) for c,i,_,_ in rows[:len(steps)]]
        torch.set_rng_state(cp['rng'])
        if cp['carry'] is not None:
            x,t,pose,version,published=cp['carry']
            carry=Snapshot(x.to(device),t.to(device),pose,version,published)
        del cp
    offset=len(steps)
    start=time.monotonic()-(steps[-1]['elapsed'] if steps else 0.)
    def report():
        payload=dict(steps=steps,device=device,epoch=number,bursts=size,weights=WEIGHTS,grads=grads,
                     mean=float(np.mean([r['loss'] for r in steps])) if steps else None,
                     peak_mb=torch.cuda.max_memory_allocated()//1048576 if device=='cuda' else 0)
        atomic(WEB/(stage+'.json'),payload)
    report()
    opt.zero_grad(set_to_none=True)
    for j,(c,k,previous,follow,(raw,y,v)) in enumerate(batches(rows[offset:]),offset):
        tag=c.e['tag']
        assert (expected==(tag,k) if previous else expected is None)
        assert (carry is not None)==previous
        with torch.autocast(device,dtype=torch.bfloat16):
            out=net(raw,carry)
            carry=out['state'].detach() if follow else None
            expected=(tag,k+WINDOW) if follow else None
            assert out['available'].all()
            terms,plan=objective(out['xy'],y.to(device),v.to(device))
            depth=depth_loss(out,raw)
            loss=plan+.02*depth
        (loss/min(3,size-3*(j//3))).backward()
        if j==0:
            grads={name:float(torch.stack([p.grad.detach().float().square().sum() for p in getattr(net,name).parameters()
                        if p.grad is not None]).sum().sqrt())
                   for name in ('visual','lidar','writer','spatial','shared','planner')}
            assert all(np.isfinite(z) and z>0 for z in grads.values()),grads
            print('gradients',grads)
        commit=(j+1)%3==0 or j+1==size
        if commit:
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
        row=dict(clip=tag,start=k,prior=previous,loss=float(loss.detach()),device=device,
                 parts={key:float(t.detach()) for key,t in terms.items()},elapsed=time.monotonic()-start)
        steps.append(row)
        if pilot or (j+1)%8==0 or j+1==size:
            report()
            print(stage,len(steps),size,round(row['elapsed'],2),tag,k,row['loss'],flush=True)
        del raw,out,terms,loss,plan,depth
        if not pilot and commit:
            transfer=device=='cpu' and (OUT/'request-cuda').exists()
            if transfer or (j+1)%72==0 or j+1==size:
                write(recovery,dict(model=net.state_dict(),opt=opt.state_dict(),number=number,size=size,steps=steps,
                      rng=torch.get_rng_state(),expected=expected,grads=grads,
                      carry=(carry.value,carry.stamp,tuple(map(float,carry.pose)),int(carry.version),
                             int(carry.published)) if carry else None))
            if transfer and j+1<size:
                print('handoff',j+1)
                return
    if not pilot:
        assert carry is None
        write(checkpoint,dict(arch=ARCH,model=net.state_dict(),
             stats=dict(release='V1.57',epoch=number,frames=size*6,stage='joint')))
    print('done',number,size)


if __name__=='__main__':
    stage,device=sys.argv[1:3]
    number=int(sys.argv[3]) if len(sys.argv)>3 else 0
    torch.manual_seed(SEED+number)
    torch.set_num_threads(12 if stage!='eval' else 4)
    cv2.setNumThreads(1)
    if stage=='eval':
        from evaluate_acs_v157 import evaluate
        evaluate(device,number)
    else:
        assert (stage=='pilot')==(number==0)
        train(number,device)
