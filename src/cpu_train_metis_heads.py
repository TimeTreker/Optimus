"""CPU fallback for training C and D when another project is using CUDA."""
import sys
import time
import os
import torch
import numpy as np
from train_metis_head_b import step as gpu_step
from train_metis_head_b import (engine,encode,objective,groups,rows,Samples,blocks,OUT,WEB,SEED,
                               EPOCHS,read,save,atomic_json,digest)

BATCH=512
MICRO=32


def step(scene,heads,packet,idx,opt=None):
    if opt:
        opt.zero_grad(set_to_none=True)
    metrics=torch.zeros((2,4))
    for loc in idx.split(MICRO):
        x,y=encode(scene,packet,loc)
        truth=tuple(t[loc] for t in packet[-1])
        for i,h in enumerate(heads):
            loss,item=objective(h,x,y,truth)
            if opt:
                (loss*(len(loc)/len(idx))).backward()
            metrics[i]+=item*len(loc)
    if opt:
        for h in heads:
            torch.nn.utils.clip_grad_norm_(h.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return metrics/len(idx)


def init():
    scene,heads,opt=engine(True,'cpu')
    torch.set_num_threads(16)
    for h in heads:
        h.train()
    return scene,heads,opt


def pilot():
    scene,heads,opt=init()
    parts=groups()
    batch=Samples('scale','cpu').take(rows(parts['scale'][:3])[:512])
    with torch.no_grad():
        x,y=encode(scene,batch,torch.arange(8))
        base=scene.traffic.graph(x,y)
        for h in heads:
            p=h.eval()(x,y)
            for k in ('presence','center','edges'):
                torch.testing.assert_close(base[k],p[k])
    for h in heads:
        h.train()
    start=time.monotonic()
    for j in range(4):
        idx=torch.arange(j*64,j*64+64)
        v=step(scene,heads,batch,idx,opt)
        print(j,v[:,0].tolist(),round(time.monotonic()-start,2))
        if j==0:
            start=time.monotonic()
    fps=192/(time.monotonic()-start)
    for h in heads:
        assert h.encoder.temporal_gate.weight.grad.abs().sum()>0
    assert heads[1].head.stages[0].local[0].weight.grad.abs().sum()>0
    assert all(p.grad is None for p in scene.parameters()) and torch.isfinite(v).all()
    stats=dict(check=digest(OUT/'audit.json'),fps=fps,loss=v.tolist(),threads=torch.get_num_threads())
    atomic_json(OUT/'check-cd.json',stats)
    print('CPU pilot',fps)


def fit(accelerate):
    cpu=not accelerate
    device='cpu' if cpu else 'cuda'
    run=OUT/'expanded'
    run.mkdir(exist_ok=True)
    audit=digest(OUT/'audit.json')
    assert read(OUT/('check-cd.json' if cpu else 'pilot-cd.json'))['check']==audit
    assert not (run/'trained.json').exists()
    parts=groups()
    scene,heads,opt=init() if cpu else engine(True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=2.e-6)
    datasets={k:Samples(k,device) for k in ('scale','expert','dev')}
    track=dict(batch=BATCH,epochs=EPOCHS,seed=SEED,params=[sum(p.numel() for p in h.parameters()) for h in heads],
               audit=audit,train=444877,dev=9598,curve=[],selected=[0,0],devices={'cpu':0,'cuda':0})
    resume=run/'progress.pt'
    cursor=0
    sums=torch.zeros((2,4))
    count=0
    elapsed=0.
    if resume.exists():
        prev=torch.load(resume,map_location='cpu',weights_only=True)
        track=prev['track']
        assert track['audit']==audit
        for h,v in zip(heads,prev['heads']):
            h.load_state_dict(v)
        # Adam moment arrays are portable. Its scalar step counter follows the device backend.
        state=prev['opt']
        for group in state['param_groups']:
            group['fused']=accelerate
        for slot in state['state'].values():
            slot['step']=slot['step'].to(device)
        opt.load_state_dict(state)
        schedule.load_state_dict(prev['schedule'])
        cursor,count,sums,elapsed=(prev[k] for k in ('cursor','count','sums','seconds'))
        torch.set_rng_state(prev['rng'])
        if accelerate and prev['cuda_rng'] is not None:
            torch.cuda.set_rng_state(prev['cuda_rng'])
        print('resume',len(track['curve'])+1,cursor,count,device)
    start=time.monotonic()
    def snapshot():
        save(resume,dict(track=track,cursor=cursor,count=count,sums=sums,seconds=time.monotonic()-start+elapsed,
             heads=[h.state_dict() for h in heads],opt=opt.state_dict(),schedule=schedule.state_dict(),
             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if accelerate else None))
    if len(track['curve'])<EPOCHS and not resume.exists():
        atomic_json(WEB/'training-cd.json',dict(track,current=1,phase='train',seen=0,device=device))
    for ep in range(len(track['curve'])+1,EPOCHS+1):
        stage=dict(epoch=ep,lr=schedule.get_last_lr())
        rng=np.random.default_rng(SEED+ep)
        for update,names in [(True,('scale','expert')),(False,('dev',))]:
            phase='train' if update else 'dev'
            for head in heads:
                head.train(update)
            batch=blocks(parts,names)
            order=rng.permutation(len(batch)) if update else range(len(batch))
            for j,k in enumerate(order):
                key,ids=batch[k]
                seq=rng.permutation(len(ids)) if update else np.arange(len(ids))
                if update and j<cursor:
                    continue
                packet=datasets[key].take(ids)
                for loc in torch.as_tensor(seq,device=device).split(BATCH):
                    with torch.set_grad_enabled(update):
                        args=packet,loc,opt if update else None
                        v=step(scene,heads,*args) if cpu else gpu_step((scene,heads),*args)
                    sums+=v.cpu()*len(loc)
                    count+=len(loc)
                    if update:
                        track['devices'][device]+=len(loc)
                    if cpu or j%15==0:
                        atomic_json(WEB/'training-cd.json',dict(track,current=ep,phase=phase,seen=count,
                                   device=device,avg=(sums/count).tolist()))
                if update:
                    cursor=j+1
                    signal=OUT/('request-cuda' if cpu else 'request-cpu')
                    stop=signal.exists() and signal.stat().st_size>0
                    if stop or cursor%(1 if cpu else 20)==0:
                        snapshot()
                    if stop:
                        print('saved for device switch',cursor,count)
                        return
                if j%(1 if cpu else 20)==0 or j+1==len(batch):
                    print(ep,phase,device,count,(sums[:,0]/count).tolist(),round(time.monotonic()-start+elapsed,1))
            assert count==track[phase] and torch.isfinite(sums).all()
            stage[phase]=(sums/count).tolist()
            count=0
            sums.zero_()
        stage['seconds']=round(time.monotonic()-start+elapsed,2)
        track['curve'].append(stage)
        schedule.step()
        cursor=0
        for idx,h in enumerate(heads):
            save(run/f'head-{idx}-{ep:02}.pt',h.state_dict())
            track['selected'][idx]=min(track['curve'],key=lambda r:r['dev'][idx][0])['epoch']
        snapshot()
        atomic_json(WEB/'training-cd.json',track)
        print('completed',ep,track['devices'])
    assert sum(track['devices'].values())==EPOCHS*track['train']
    assert all(p.grad is None for p in scene.parameters())
    track['sha']=[digest(run/f'head-{j}-{ep:02}.pt') for j,ep in enumerate(track['selected'])]
    atomic_json(run/'trained.json',track)
    atomic_json(WEB/'training-cd.json',track)


if __name__=='__main__':
    if sys.argv[1]=='check-cd':
        pilot()
    else:
        fit(sys.argv[1]=='train-continue')
