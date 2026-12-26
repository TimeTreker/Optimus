"""V1.2 independent training. All ML runs inside the offline Docker image."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque,Counter
from dataclasses import asdict
from pathlib import Path
import math
import os
import sys
import time
import cv2
import numpy as np
import torch
import train_acs_native as base
from acs_native import path_encoder,encode_images
from acs_native_data import ROOT,save,read,digest
from acs_v12 import ACS12,Options
from acs_v12_labels import Stream
from acs_v12_loss import SurfaceTeacher,WEIGHTS,train_terms
from town15_intent import PROTOCOL

WEB=ROOT/'web'
VERSION='ACS-BEV-V1.2-native'
BASELINE=Path('/baseline/web/nav-v1/summary.json')
LIMIT=88
TOTAL=444877
WINDOW=10
MODULES=('visual','lidar','adapter','views','kv','writer','planner','decode','middle','detail',
         'detail_lift','mix','depth','spatial','surface','chart','lanes','forecast')


def signature():
    return dict(base.digest_source(),ego=digest((ROOT/"ego.json").read_bytes()),**{p:digest(Path(p).read_bytes()) for p in
               ('acs_v12.py','acs_v12_local.py','acs_v12_loss.py','acs_v12_labels.py','train_acs_v12.py')})


def config():
    m=read(ROOT/'manifest.json')
    frozen=read(BASELINE)
    assert frozen['manifest']==digest((ROOT/'manifest.json').read_bytes())
    assert frozen['sha']==digest(Path('/baseline/nav-v1/epoch-001.pt').read_bytes())
    assert frozen['protocol']==PROTOCOL and frozen['n']==9598 and frozen['complete']==8265
    assert m['locked']==6 and len(m['train'])==1811 and len(m['dev'])==43
    assert sum(e['n'] for e in m['train'])==TOTAL
    base.manifest=m
    return m,frozen


def setup(device):
    torch.manual_seed(base.SEED)
    cv2.setNumThreads(1)
    torch.set_num_threads(4 if device=='cuda' else 22)
    net=ACS12().to(device).train()
    teacher=path_encoder().to(device).eval().requires_grad_(False)
    points=SurfaceTeacher().to(device)
    assert all(p.requires_grad for p in net.parameters())
    assert not any(p.requires_grad for t in (teacher,points) for p in t.parameters())
    return net,teacher,points


def prefetch(jobs,epoch,slot,offset,cuda):
    # Bounded ordered queue. Concurrent reads are only for independent raw files.
    # The student sees only events released by the original scheduler.
    def batches(pool):
        for k in range(slot,len(jobs)):
            clip=Stream(jobs[k],epoch)
            a=offset if k==slot else 0
            while a<clip.e['n']:
                b=min([a+WINDOW,clip.e['n']]+[j for j in clip.resets if j>a])
                needed=range(a,b)
                reads=[(i,pool.submit(clip.packet,i)) for i in needed if i not in clip.latest]
                future=np.unique(clip.supervision.future[a:b])
                targets=[pool.submit(clip.supervision.returns,int(i)) for i in future if i>=0]
                for i,f in reads:
                    clip.latest[i]=f.result()
                for f in targets:
                    f.result()
                raw,aux,y,valid,labels=clip.window(a,b,True)
                if cuda:
                    labels={key:v.pin_memory() for key,v in labels.items()}
                yield k,clip,a,b,(raw,aux,y,valid,labels)
                a=b
    with ThreadPoolExecutor(8) as pool,ThreadPoolExecutor(1) as producer:
        it=batches(pool)
        pending=deque(producer.submit(next,it,None) for _ in range(4))
        try:
            while pending:
                tick=time.monotonic()
                rec=pending.popleft().result()
                if rec is None:
                    return
                pending.append(producer.submit(next,it,None))
                yield (*rec,time.monotonic()-tick)
        finally:
            for f in pending:
                f.cancel()


def update(models,opt,clip,batch,state,device,profile,audit=False,bench=False):
    net,teacher,points=models
    raw,aux,y,ok,labels=batch
    burst=len(raw[1])>40 or sum(len(f.writes) for f in raw[0])>46
    need=burst
    if device=='cuda':
        available=torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()-torch.cuda.memory_allocated()
        need=need or available<27*2**30
    net.visual.set_grad_checkpointing(need)
    net.writer.checkpoint_writes=need or profile=='recompute'
    net.writer.fast=profile=='fused'
    opt.zero_grad(set_to_none=True)
    expert=clip.e['name']=='expert'
    ok=ok.clone()
    for j,f in enumerate(raw[0]):
        if any(k in clip.resets for k in range(f.index-4,f.index+1)):
            ok[j]=False
    marks=[]
    def mark():
        if bench:
            event=torch.cuda.Event(enable_timing=True)
            event.record()
            marks.append(event)
    mark()
    with torch.no_grad(),base.amp(device):
        dense=encode_images(teacher,aux[0],device)
    mark()
    with base.amp(device):
        out=net(raw,state,auxiliary=True)
        mark()
        terms,counts,loss=train_terms(net,out,raw,aux,y,ok,expert,clip.hold,teacher,points,labels,dense)
    del dense
    mark()
    grad=None
    if loss is not None:
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        mark()
        opt.step()
        mark()
    if device=='cuda':
        torch.cuda.synchronize()
    stats=dict(counts=counts,terms={k:float(v.detach()) for k,v in terms.items()},
               loss=None if loss is None else float(loss.detach()),gradient=0. if grad is None else float(grad),
               usable=int(out['available'].sum()),versions=sum(len(f.writes) for f in raw[0]),
               recompute=net.writer.checkpoint_writes,images=len(raw[1]))
    if loss is not None and not math.isfinite(stats['loss']):
        raise FloatingPointError('non-finite V1.2 loss')
    if bench:
        stats['ms']=[a.elapsed_time(b) for a,b in zip(marks,marks[1:])]
    if audit:
        stats['grads']={k:base.magnitude(getattr(net,k)) for k in MODULES}
        stats['blocks']=[base.magnitude(b) for b in net.visual.blocks]
        stats['missing']=[k for k,p in net.named_parameters() if p.grad is None]
        assert all(p.grad is None for t in (teacher,points) for p in t.parameters())
    return out['state'].detach() if out['state'] else None,stats


def pilot(device):
    assert not (ROOT/'latest.pt').exists()
    m,frozen=config()
    models=setup(device)
    net=models[0]
    init={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    # Same initial weights, same raw events and optimizer for each timing trial.
    # No pilot update is used to initialize a formal training run.
    profiles=['recompute','retain','fused'] if device=='cuda' else ['retain']
    cases=[('scale-0',10),('expert-312',10)]
    rows=[]
    for tag,i in cases:
        entry=next(e for e in m['train'] if e['tag']==tag)
        clip=Stream(entry,1,hold=-1,drop=False)
        sample=clip.window(i,i+WINDOW,True)
        ref=None
        for r in range(3 if device=='cuda' else 1):
            for profile in (profiles if r%2==0 else profiles[::-1]):
                if (ROOT/'yield-request').exists():
                    raise SystemExit(75)
                net.load_state_dict(init)
                opt=base.optimizer(net,device)
                if device=='cuda':
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                t=time.perf_counter()
                state,d=update(models,opt,clip,sample,None,device,profile,bench=device=='cuda')
                elapsed=time.perf_counter()-t
                peak=torch.cuda.max_memory_allocated()//2**20 if device=='cuda' else 0
                g=torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])
                if ref is None:
                    ref=d,state,g
                cosine=float(torch.nn.functional.cosine_similarity(g,ref[2],dim=0))
                diff=abs(d['loss']-ref[0]['loss'])
                same=d['counts']==ref[0]['counts'] and torch.equal(state.stamp,ref[1].stamp)
                good=same and cosine>.999 and diff<.002 and peak<28400
                row=dict(tag=tag,profile=profile,rep=r,seconds=elapsed,peak_mib=peak,loss=d['loss'],
                         cosine=cosine,loss_delta=diff,same=same,ok=good,ms=d.get('ms'))
                rows.append(row)
                print('paired',row)
                save(WEB/'benchmark.json',rows)
                del state,g,opt
        del ref
    def rate(p):
        data=[x for x in rows if x['profile']==p and (device=='cpu' or x['rep']>0)]
        return len(data)*WINDOW/sum(x['seconds'] for x in data) if all(x['ok'] for x in data) else 0.
    rates={p:rate(p) for p in profiles}
    profile=max(rates,key=rates.get)
    assert rates[profile]>0
    net.load_state_dict(init)
    opt=base.optimizer(net,device)
    checks=[]
    for tag in ('expert-312','expert-312','scale-0'):
        e=next(e for e in m['train'] if e['tag']==tag)
        c=Stream(e,1,hold=1,drop=True)
        _,d=update(models,opt,c,c.window(10,20,True),None,device,profile,audit=True)
        checks.append(d)
        print('gradient',tag,d['loss'],d['counts'],d['grads'],d['missing'][:8])
    assert all(max(r['grads'][k] for r in checks)>0 for k in MODULES)
    assert all(min(r['blocks'])>0 for r in checks)
    assert not set.intersection(*(set(r['missing']) for r in checks))
    assert checks[1]['counts']['plan']>0 and checks[-1]['counts']['plan']==0
    assert checks[-1]['counts']['link']>0 and checks[-1]['counts']['change']>0
    base.atomic(ROOT/'start.pt',dict(arch=VERSION,model=init))
    spec=dict(arch=VERSION,device=device,profile=profile,rates=rates,checks=checks,
        manifest=frozen['manifest'],baseline=frozen['sha'],baseline_score=frozen['scores'][1],
        source=signature(),options=asdict(net.options),params=sum(p.numel() for p in net.parameters()),
        loss=WEIGHTS,navigation=read(ROOT/'navigation.json'),limit=LIMIT,counts=m['counts'],locked=6,seed=base.SEED)
    save(WEB/'pilot.json',spec)
    print('QUALIFIED',profile,rates,spec['params'])


def train(device):
    from acs_v12_review import preview,validate
    m,baseline=config()
    spec=read(WEB/'pilot.json')
    assert spec['source']==signature() and spec['manifest']==baseline['manifest'] and spec['arch']==VERSION
    assert spec['navigation']==read(ROOT/'navigation.json')
    profile=spec['profile'] if device=='cuda' else 'retain'
    models=setup(device)
    net=models[0]
    opt=base.optimizer(net,device)
    state=None
    latest=ROOT/'latest.pt'
    s=dict(epoch=1,slot=0,frames=0,offset=0,steps=0,trained=0,elapsed=0.,total=TOTAL,limit=LIMIT,
           arch=VERSION,history=[],curve=[],groups=dict(scale=0,expert=0),sums={},num={},counts={},preview=-1)
    if latest.exists():
        ck=torch.load(latest,map_location='cpu',weights_only=True)
        assert ck['arch']==VERSION and ck['spec']==spec
        net.load_state_dict(ck['model'])
        for g in ck['optimizer']['param_groups']:
            g['fused']=device=='cuda'
        opt.load_state_dict(ck['optimizer'])
        state=base.restore(ck['memory'],device)
        torch.set_rng_state(ck['rng'])
        if device=='cuda' and ck['cuda'] is not None:
            torch.cuda.set_rng_state(ck['cuda'])
        s=ck['progress']
        del ck
    else:
        init=torch.load(ROOT/'start.pt',map_location='cpu',weights_only=True)
        assert init['arch']==VERSION
        net.load_state_dict(init['model'])
    s.update(device=device,profile=profile)
    net.writer.fast=profile=='fused'
    origin=time.monotonic()
    last=s['elapsed']
    recent=deque(maxlen=64)
    warmed=0
    s.pop('rate',None)
    def report(phase,**fields):
        s['elapsed']=last+time.monotonic()-origin
        means={name:v/s['num'][name] for name,v in s['sums'].items()}
        save(WEB/'live.json',dict(s,phase=phase,means=means,updated=time.time(),**fields))
        return means
    def persist():
        base.atomic(latest,dict(arch=VERSION,spec=spec,model=net.state_dict(),optimizer=opt.state_dict(),
                    progress=s,memory=base.serialize(state),rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state() if device=='cuda' else None))
    def interrupt():
        if (ROOT/'yield-request').exists():
            report('switch')
            persist()
            raise SystemExit(75)
    while s['epoch']<=LIMIT:
        epoch=s['epoch']
        jobs=base.order(epoch)
        assert sum(e['n'] for e in jobs[:s['slot']])+s['offset']==s['frames']
        assert (epoch-1)*TOTAL+s['frames']==s['trained']
        first=s['frames']
        began=time.monotonic()
        report('train')
        for slot,clip,a,b,batch,stall in prefetch(jobs,epoch,s['slot'],s['offset'],device=='cuda'):
            interrupt()
            assert (s['slot'],s['offset'])==(slot,a)
            assert a==0 or state is not None
            tick=time.monotonic()
            e=clip.e
            audit=s['steps'] in (0,1,2,8) or s['steps']%256==0
            state,stats=update(models,opt,clip,batch,state,device,profile,audit=audit)
            elapsed=time.monotonic()-tick
            if warmed>=2:
                recent.append((b-a,elapsed+stall,stall))
                count,wall,waiting=map(sum,zip(*recent))
                s['rate']=dict(fps=count/wall,epoch_hours=TOTAL*wall/count/3600,windows=len(recent),
                       wait_fraction=waiting/wall,frames=count,
                       peak_mib=torch.cuda.max_memory_allocated()//2**20 if device=='cuda' else None)
            warmed+=1
            s.update(offset=b,tag=e['tag'],last=stats,hold=clip.hold)
            s['frames']+=b-a
            s['trained']+=b-a
            s['groups'][e['name']]+=b-a
            if audit:
                s['grads']=stats['grads']
            for k,v in stats['counts'].items():
                s['counts'][k]=s['counts'].get(k,0)+v
            if stats['loss'] is not None:
                s['steps']+=1
                for k,v in dict(total=stats['loss'],**stats['terms']).items():
                    s['sums'][k]=s['sums'].get(k,0.)+v
                    s['num'][k]=s['num'].get(k,0)+1
                s['curve']=(s['curve']+[[s['steps'],stats['loss'],e['name'],stats['terms'].get('plan')]])[-256:]
            if b==e['n']:
                state=None
                s.update(offset=0,slot=slot+1)
            report('train')
            interrupt()
            step=s['steps']
            if (step in (1,32,128) or step%512==0) and step!=s['preview']:
                persist()
                report('sample')
                preview(net,device,step,interrupt)
                s['preview']=step
                print('preview',epoch,step,s['frames'],s.get('rate'))
                report('train')
            if step%128==0 or step in (4,16):
                persist()
        assert s['frames']==TOTAL and s['groups']==dict(scale=321046,expert=123831)
        end=time.monotonic()
        means=report('dev',dev_frames=0)
        persist()
        results=validate(net,device,m['dev'],epoch,report,interrupt)
        timing=base.complete_gpu_epoch(device,first,s['frames'],began,end,time.monotonic())
        metrics=dict(epoch=epoch,steps=s['steps'],means=means,counts=s['counts'],gpu_timing=timing,**results)
        s['history'].append(metrics)
        epoch_ck=dict(arch=VERSION,model=net.state_dict(),stats=metrics,spec=spec)
        base.atomic(ROOT/f'epoch-{epoch:03d}.pt',epoch_ck)
        if metrics['ade']<s.get('best',math.inf):
            s['best']=metrics['ade']
            base.atomic(ROOT/'best.pt',epoch_ck)
        save(WEB/'epochs.json',s['history'])
        print('epoch',epoch,metrics)
        s.update(epoch=epoch+1,frames=0,slot=0,offset=0,counts={},sums={},num={},groups=dict(scale=0,expert=0))
        persist()
    assert s['trained']==LIMIT*TOTAL
    report('done')


if __name__=='__main__':
    action,device=sys.argv[1:]
    assert device in ('cpu','cuda')
    {'train':train,'pilot':pilot}[action](device)
