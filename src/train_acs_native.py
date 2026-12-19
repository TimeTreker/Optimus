"""Native ACS-BEV V1.1 P2-P5, offline Town15. No legacy model state."""
import json
import os
import time
import sys
import math
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import torch
from acs_native import NativeACS, Snapshot, path_encoder, loss_terms, objective, encode_images
from acs_native_stream import Clip
from acs_native_data import read,save,digest,ROOT,VIEWS
from town15_intent import PROTOCOL

WEB=ROOT/'web'
LIMIT=88
SEED=1701
WINDOW=10
FAST=os.getenv('ACS_NATIVE_FAST','0')=='1'
NAMES=('plan','cl','mv','temp','mask')
TOTAL=444877
VERSION='ACS-BEV-V1.1-native'
MODULES=('visual','lidar','adapter','views','kv','writer','planner','decode')


def atomic(file,value):
    tmp=file.with_suffix('.writing')
    torch.save(value,tmp)
    tmp.replace(file)


def amp(device):
    return torch.autocast(device,dtype=torch.bfloat16)


def setup(device):
    torch.manual_seed(SEED)
    cv2.setNumThreads(1)
    torch.set_num_threads(24 if FAST and device=='cpu' else 8)
    net=NativeACS().to(device).train()
    if FAST:
        # Preserve the full temporal graph. Spend spare memory on activations
        # instead of re-running all 12 ViT blocks during backpropagation.
        net.visual.set_grad_checkpointing(False)
        net.writer.checkpoint_writes=False
    teacher=path_encoder().to(device).requires_grad_(False).eval()
    assert not any(p.requires_grad for p in teacher.parameters())
    assert not {p.data_ptr() for p in teacher.parameters()}&{p.data_ptr() for p in net.parameters()}
    return net,teacher


def optimizer(net,device):
    params=[[],[]]
    for name,p in net.named_parameters():
        if p.requires_grad:
            params[int(name.startswith(('visual.','lidar.')))].append(p)
    return torch.optim.AdamW([dict(params=ps,lr=lr) for ps,lr in zip(params,[1.e-4,1.e-5])],
                             weight_decay=.01,fused=device=='cuda')


def magnitude(module):
    xs=[p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(xs).norm()) if xs else 0.


def teacher_targets(teacher, images):
    # CPU autograd and autocast scopes are thread-local.
    torch.set_num_threads(7)
    with torch.no_grad(), amp('cpu'):
        return encode_images(teacher,images,'cpu')


def update(net,teacher,opt,batch,state,clip,device,stage='p5',audit=False):
    raw,aux,y,ok=batch
    if FAST:
        # Bound peak memory on bursts of delayed images and smaller devices.
        # Activation checkpointing is independent of the training checkpoint.
        burst=len(raw[1])>40 or sum(len(f.writes) for f in raw[0])>46
        small=device=='cuda' and torch.cuda.get_device_properties(0).total_memory<30*1024**3
        net.visual.set_grad_checkpointing(burst or small)
        net.writer.checkpoint_writes=burst or device=='cuda'
    opt.zero_grad(set_to_none=True)
    expert=clip.e['name']=='expert'
    if stage=='p5':
        ok=ok.clone()
        for j,f in enumerate(raw[0]):
            if any(k in clip.resets for k in range(f.index-4,f.index+1)):
                ok[j]=False
    with amp(device):
        dense=None
        if FAST and device=='cpu' and aux[0]:
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending=pool.submit(teacher_targets,teacher,aux[0])
                out=net(raw,state)
                dense=pending.result()
        else:
            out=net(raw,state)
        terms,counts=loss_terms(net,out,y,ok,aux,teacher,clip.hold,expert,dense=dense)
        loss=objective(terms,stage)
    diag=dict(counts=counts,terms={k:float(v.detach()) for k,v in terms.items()},
              loss=None,gradient=0.,usable=int(out['available'].sum()),
              versions=sum(len(f.writes) for f in raw[0]),
              variance=float(out['feature'][-1].detach().var(0).mean()))
    if loss is not None:
        if not bool(torch.isfinite(loss)):
            raise ValueError('non-finite objective')
        loss.backward()
        diag.update(loss=float(loss.detach()))
        diag['gradient']=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
        if audit:
            diag['grads']={k:magnitude(getattr(net,k)) for k in MODULES}
            diag['blocks']=[magnitude(b) for b in net.visual.blocks]
            diag['context']=magnitude(net.writer.context)
            diag['query']=magnitude(net.writer.query)
            diag['offset']=magnitude(net.writer.offset)
            diag['gate']=magnitude(net.writer.gate)
            diag['unused']=[k for k,p in net.named_parameters() if p.requires_grad and p.grad is None]
            assert not any(p.grad is not None for p in teacher.parameters())
        opt.step()
    return (out['state'].detach() if out['state'] is not None else None),diag


def digest_source():
    return {name:digest(Path(name).read_bytes()) for name in
            ('town15_intent.py','acs_native.py','acs_native_data.py','acs_native_stream.py','train_acs_native.py',
             'acs_clock.py','train_acs_native_points.py','dinov3_camera.py')}


@torch.no_grad()
def isolation(net,entry,device):
    net.eval()
    clip=Clip(entry,0,hold=1,drop=True)
    raw,labels,y,valid=clip.window(0,6,True)
    assert all(m!=1 for i,m in raw[1]) and any(m==1 for i,m in labels[0])
    with amp(device):
        init=net(raw)
        for k in labels[0]:
            if k[1]==1:
                labels[0][k]=torch.zeros_like(labels[0][k])
        for (i,m) in raw[1]:
            if i>=3:
                raw[1][i,m]=torch.zeros_like(raw[1][i,m])
        for i in raw[2]:
            if i>=3:
                x,c=raw[2][i]
                raw[2][i]=torch.zeros_like(x),c
        changed=net(raw)
    torch.testing.assert_close(init['feature'][:3],changed['feature'][:3],atol=1.e-5,rtol=1.e-5)
    torch.testing.assert_close(init['xy'][:3],changed['xy'][:3],atol=.0001,rtol=.0001)
    assert not torch.equal(init['feature'][4:],changed['feature'][4:])
    assert not (init['stamp'][:,:,1]>=0).any()
    for s,f in zip(init['stamp'],raw[0]):
        assert not (s>f.deadline).any()
    net.train()


def pilot(device):
    assert not (ROOT/'latest.pt').exists()
    net,teacher=setup(device)
    entry=next(e for e in manifest['train'] if e['name']=='expert')
    isolation(net,entry,device)
    print('sensor isolation and prefix passed',flush=True)
    clip=Clip(entry,1,hold=1,drop=True)
    sample=clip.window(0,10 if device=='cuda' else 6,True)
    opt=optimizer(net,device)
    checks=[]
    for stage in ('p2','p3','p4','p4','p4','p5'):
        for name,p in net.named_parameters():
            p.requires_grad_(stage=='p5' or (stage=='p4' and name.startswith('planner.')) or
                             (stage in ('p2','p3') and not name.startswith(('visual.','planner.'))))
        _,diag=update(net,teacher,opt,sample,None,clip,device,stage,True)
        checks.append(dict(stage=stage,**diag))
        print(stage,diag['loss'],diag['counts'],diag['grads'],flush=True)
        if stage=='p2':
            assert min(diag['grads'][k] for k in ('adapter','writer','decode','lidar'))>0
        if stage=='p3':
            assert diag['gate']>0 and diag['counts']['temp']>0 and diag['counts']['mask']>0
        if stage=='p4':
            assert diag['grads']['planner']>0 and diag['grads']['visual']==0
        if stage=='p5':
            assert all(diag['grads'].values()) and min(diag['blocks'])>0
            assert diag['context']>0 and diag['query']>0 and diag['offset']>0 and diag['gate']>0
    assert checks[4]['loss']<checks[2]['loss']
    # The small initialization run is recorded separately and is never
    # counted toward the training manifest. Verify complete student serialization.
    result=dict(arch=VERSION,fast=FAST,threads=torch.get_num_threads(),all_queries=True,queries=20000,image_context_tokens=112,manifest=digest((ROOT/'manifest.json').read_bytes()),
                source=digest_source(),pilot=entry['tag'],checks=checks,seed=SEED,steps=len(checks),
                params=sum(p.numel() for p in net.parameters() if p.requires_grad),
                peakMB=torch.cuda.max_memory_allocated()//10**6 if device=='cuda' else None,
                counts=manifest['counts'],locked=6,limit=LIMIT,device=device)
    atomic(ROOT/'start.pt',dict(arch=VERSION,model=net.state_dict()))
    net.load_state_dict(torch.load(ROOT/'start.pt',map_location='cpu',weights_only=True)['model'])
    save(WEB/'pilot.json',result)
    print('P5 ready',result['params'],result['peakMB'],flush=True)

def prediction_summary(output,y,ok):
    p=output['xy'].detach().cpu()
    active=output['available'].cpu()
    full=ok.all(1)&active
    error=torch.linalg.vector_norm(p-y,dim=2)
    speed=torch.tensor([r.ego[0]*12. for r in output['frames']])
    naive=torch.zeros_like(y)
    naive[:,:,0]=speed[:,None]*torch.arange(.5,3.1,.5)
    base=torch.linalg.vector_norm(naive-y,dim=2)
    return dict(n=len(y),available=int(active.sum()),complete=int(full.sum()),
                ade=float(error[full].mean(1).sum()),fde=float(error[full,-1].sum()),
                linear=float(base[full].mean(1).sum()))


def reduce_metrics(totals):
    n=totals['complete']
    return dict(n=totals['n'],available=totals['available'],complete=n,
                excluded=totals['n']-n,**{k:totals[k]/n if n else None for k in ('ade','fde','linear')})


@torch.no_grad()
def preview(net,device,step):
    # Deterministic first 32 frames from a development recording, unmasked.
    entry=next(e for e in manifest['dev'] if e['tag']=='dev-308')
    clip=Clip(entry,0)
    dest=WEB/'preview'
    dest.mkdir(exist_ok=True)
    rows=[]
    previous=None
    total=Counter()
    net.eval()
    for start in range(0,32,8):
        raw,_,y,ok=clip.window(start,start+8,False)
        with amp(device):
            out=net(raw,previous)
        previous=out['state']
        total.update(prediction_summary(out,y,ok))
        value=out['feature'].detach().var(2).sqrt().cpu().numpy()
        times=out['stamp'].cpu().numpy()
        for j,f in enumerate(raw[0]):
            for name in VIEWS:
                source=Path(entry['folder'])/clip.files[f.index][name]
                target=dest/(str(f.frame)+'-'+name+'.jpg')
                if not target.exists():
                    target.write_bytes(source.read_bytes())
            stamp=times[j]
            known=stamp.max(1)>=0
            age=(f.deadline-stamp.max(1))/1.e6
            m=value[j]
            lo,hi=np.percentile(m[known],[5,95]) if known.any() else (0.,1.)
            intensity=np.clip((m-lo)/max(.0001,hi-lo),0,1)
            pixels=np.where(known,1+np.rint(intensity*254),0).reshape(200,100).astype('u1')
            ages=np.where(known,1+np.rint(np.clip(age/1.2,0,1)*254),0).reshape(200,100).astype('u1')
            import base64
            def png(u):
                return base64.b64encode(cv2.imencode('.png',u[::-1,::-1])[1]).decode()
            rows.append(dict(meta=out['meta'][j],index=f.index,mask=ok[j].tolist(),
                        xy=out['xy'][j].cpu().tolist(),target=y[j].tolist(),
                        active=bool(out['available'][j]),live=list(f.live),
                        cells=int(known.sum()),heat=png(pixels),age=png(ages),
                        speed=f.ego[0]*12,goal=list(map(float,f.goal))))
    save(WEB/'sample.json',dict(step=step,protocol=PROTOCOL,tag=entry['tag'],rows=rows,**reduce_metrics(total)))
    net.train()


@torch.no_grad()
def validate(net,device,report):
    net.eval()
    total=Counter()
    for k,e in enumerate(manifest['dev']):
        clip=Clip(e,0)
        state=None
        for a,b,(raw,_,y,ok) in clip.batches(n=WINDOW,learn=False):
            with amp(device):
                out=net(raw,state)
            state=out['state']
            total.update(prediction_summary(out,y,ok))
            if (ROOT/'yield-request').exists():
                return None
        report('dev',dev_frames=total['n'])
    net.train()
    assert total['n']==9598
    return reduce_metrics(total)


def serialize(state):
    if state is None:
        return None
    return dict(value=state.value.detach().cpu(),stamp=state.stamp.cpu(),pose=tuple(map(float,state.pose)),
                version=state.version,published=state.published)


def restore(obj,device):
    if not obj:
        return None
    return Snapshot(obj['value'].to(device),obj['stamp'].to(device),obj['pose'],obj['version'],obj['published'])


def order(epoch):
    # Interleave collection types without changing the once-per-epoch set.
    rng=np.random.default_rng(SEED+epoch)
    jobs=manifest['train']
    groups={name:rng.permutation([i for i,r in enumerate(jobs) if r['name']==name]).tolist()
            for name in ('scale','expert')}
    indices=[]
    while any(groups.values()):
        for name in ('expert','scale','scale','scale','scale'):
            if groups[name]:
                indices.append(groups[name].pop())
    assert sorted(indices)==list(range(1811))
    return [jobs[i] for i in indices]


def pipeline(clip,start):
    def fetch(it):
        return next(it,None)
    it=clip.batches(offset=start,n=WINDOW)
    with ThreadPoolExecutor(1) as pool:
        batch=fetch(it)
        while batch is not None:
            pending=pool.submit(fetch,it)
            yield batch
            batch=pending.result()


def complete_gpu_epoch(device,first_frame,frames,begin,end_train,end_dev):
    # Never attribute a mixed, resumed or truncated epoch to one GPU session.
    if device!='cuda' or first_frame!=0 or frames!=TOTAL:
        return None
    duration=end_train-begin
    return dict(frames=frames,training_seconds=duration,training_fps=frames/duration,
                dev_seconds=end_dev-end_train,cycle_seconds=end_dev-begin)


def publish_gpu_timing(progress,device,path):
    # The live view is overwritten on CPU fallback. Preserve real GPU samples.
    rate=progress.get('rate')
    if device!='cuda' or not rate or rate['device']!='cuda' or not rate['n']:
        return
    full=[dict(epoch=h['epoch'],**h['gpu_timing']) for h in progress['history'] if h.get('gpu_timing')]
    save(path,dict(epoch=progress['epoch'],step=progress['steps'],updated=time.time(),
                   epoch_frames=TOTAL,rate=rate,full_epochs=full))


def pilot_spec():
    resume=ROOT/('fast-pilot.json' if FAST else 'resume-pilot.json')
    qualified=ROOT/'nav-v1'/'qualification'/'web'/'pilot.json'
    if FAST and qualified.exists():
        resume=qualified
    return read(resume if (ROOT/'latest.pt').exists() and resume.exists() else WEB/'pilot.json')


def import_first_epoch(s, spec):
    """Rebase model selection only from a verified, same-weight full replay."""
    if not s['history'] or s['history'][0].get('protocol')==PROTOCOL:
        return False
    if len(s['history'])!=1 or s['epoch']!=2:
        raise ValueError('All historical epochs need paired evaluation before migration')
    first=s['history'][0]
    result=read(WEB/'nav-v1'/'summary.json')
    frozen=ROOT/'nav-v1'/'epoch-001.pt'
    assert result['protocol']==PROTOCOL and result['epoch']==first['epoch']==1
    assert result['original']==first and result['manifest']==spec['manifest']
    assert result['sha']==digest(frozen.read_bytes())
    assert result['n']==first['n']==9598 and result['complete']==first['complete']==8265
    old,new,linear=result['scores']
    assert abs(old['ade']-first['ade'])<.001 and abs(old['fde']-first['fde'])<.001
    assert abs(linear['ade']-first['linear'])<1.e-5
    assert math.isfinite(new['ade']) and math.isfinite(new['fde'])
    corrected=dict(first,ade=new['ade'],fde=new['fde'],linear=linear['ade'],
                   protocol=PROTOCOL,original=first)
    saved=torch.load(frozen,map_location='cpu',weights_only=True)
    assert saved['stats']==first and saved['arch']==VERSION
    saved['stats']=corrected
    atomic(ROOT/'best-nav.pt',saved)
    s['history']=[corrected]
    s['best']=corrected['ade']
    return True


def train(device):
    spec=pilot_spec()
    assert bool(spec.get('fast',False))==FAST
    assert spec['arch']==VERSION and spec['source']==digest_source()
    assert spec['manifest']==digest((ROOT/'manifest.json').read_bytes())
    net,teacher=setup(device)
    opt=optimizer(net,device)
    state=None
    latest=ROOT/'latest.pt'
    s=dict(epoch=1,frames=0,slot=0,offset=0,steps=0,trained=0,elapsed=0.,
           epoch_groups={'scale':0,'expert':0},empty={},observations={},skips=0,
           history=[],last={},curve=[],device=device,arch=VERSION,limit=LIMIT,total=TOTAL,
           versions=0,preview=-1,valid_plans=0,processed_experts=0)
    if latest.exists():
        saved=torch.load(latest,map_location='cpu',weights_only=True)
        assert saved['arch']==VERSION and saved['digest']==spec['manifest']
        net.load_state_dict(saved['model'])
        # AdamW decides where to put each step tensor during load, based
        # on the SAVED group's fused flag. Set it for the target first.
        for group in saved['optimizer']['param_groups']:
            group['fused']=device=='cuda'
        opt.load_state_dict(saved['optimizer'])
        s=saved['progress']
        state=restore(saved['memory'],device)
        torch.set_rng_state(saved['rng'])
        if device=='cuda' and saved['cuda'] is not None:
            torch.cuda.set_rng_state(saved['cuda'])
        del saved
        print('resuming',s['epoch'],s['slot'],s['offset'],s['steps'])
    else:
        net.load_state_dict(torch.load(ROOT/'start.pt',map_location='cpu',weights_only=True)['model'])
    migrated=import_first_epoch(s,spec)
    s['protocol']=PROTOCOL
    origin=time.monotonic()
    before=s['trained']
    elapsed=s['elapsed']
    s['device']=device
    s['fast']=FAST
    s['threads']=torch.get_num_threads()
    s['teacher_threads']=7 if FAST and device=='cpu' else 0
    recent=[]
    warmed=0
    s.pop('rate',None)
    def report(phase,**extra):
        t=time.monotonic()-origin
        s['elapsed']=elapsed+t
        result=dict(s,phase=phase,updated=time.time(),fps=(s['trained']-before)/max(.01,t),**extra)
        save(WEB/'live.json',result)

    def persist():
        atomic(latest,dict(arch=VERSION,digest=spec['manifest'],model=net.state_dict(),
               optimizer=opt.state_dict(),progress=s,memory=serialize(state),
               rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if device=='cuda' else None))

    def pause():
        publish_gpu_timing(s,device,WEB/'gpu-timing.json')
        report('switch')
        persist()
        raise SystemExit(75)

    if s['preview']<0 or migrated:
        report('sample')
        preview(net,device,s['steps'])
        s['preview']=s['steps']
        persist()
    while s['epoch']<=LIMIT:
        first_frame=s['frames']
        begin_epoch=time.monotonic()
        jobs=order(s['epoch'])
        assert sum(e['n'] for e in jobs[:s['slot']])+s['offset']==s['frames']
        assert (s['epoch']-1)*TOTAL+s['frames']==s['trained']
        while s['slot']<len(jobs):
            e=jobs[s['slot']]
            s['tag']=e['tag']
            clip=Clip(e,s['epoch'])
            s['hold']=clip.hold
            s['events']=dict(clip.counts)
            assert s['offset']==0 or state is not None
            tick=time.monotonic()
            for a,b,batch in pipeline(clip,s['offset']):
                if (ROOT/'yield-request').exists():
                    pause()
                assert a==s['offset']
                record=(s['steps']%128==0)
                state,diag=update(net,teacher,opt,batch,state,clip,device,audit=record)
                if record and 'grads' in diag:
                    s['grads']=diag['grads']
                # CUDA operations can be pending after optimizer.step. Time the
                # whole batch, including loader stalls, without a sync per op.
                if device=='cuda':
                    torch.cuda.synchronize()
                duration=time.monotonic()-tick
                if warmed>=2:
                    recent=(recent+[(b-a,duration)])[-64:]
                    n=sum(k for k,_ in recent)
                    wall=sum(t for _,t in recent)
                    s['rate']=dict(n=n,seconds=wall,fps=n/wall,epoch_hours=TOTAL*wall/n/3600,
                                   device=device,windows=len(recent),last_seconds=duration)
                    if device=='cuda':
                        s['rate']['peak_mb']=torch.cuda.max_memory_allocated()//10**6
                warmed+=1
                s['frames']+=b-a
                s['trained']+=b-a
                s['epoch_groups'][e['name']]+=b-a
                s['offset']=b
                s['versions']+=diag['versions']
                s['last']=diag
                if diag['loss'] is not None:
                    s['steps']+=1
                    s['curve']=(s['curve']+[[s['steps'],diag['loss'],e['name']]])[-160:]
                else:
                    s['skips']+=1
                for k in NAMES:
                    n=diag['counts'].get(k,0)
                    s['observations'][k]=s['observations'].get(k,0)+n
                    s['empty'][k]=s['empty'].get(k,0)+int(n==0)
                s['valid_plans']+=diag['usable']
                if e['name']=='expert':
                    s['processed_experts']+=b-a
                if b==e['n']:
                    s.update(slot=s['slot']+1,offset=0)
                    state=None
                report('train')
                if warmed in (3,6,10,18,34,66) or warmed%64==0:
                    publish_gpu_timing(s,device,WEB/'gpu-timing.json')
                step=s['steps']
                if (ROOT/'yield-request').exists():
                    pause()
                if step>0 and (step in (1,8,32,128) or step%256==0) and step!=s['preview']:
                    report('sample')
                    preview(net,device,step)
                    s['preview']=step
                    persist()
                    print('sample',step,s['epoch'],s['frames'],e['tag'],diag['loss'])
                elif step%64==0 or step==4 or warmed==4:
                    persist()
                tick=time.monotonic()
        assert s['frames']==TOTAL and s['epoch_groups']=={'scale':321046,'expert':123831}
        train_end=time.monotonic()
        report('dev')
        persist()
        result=validate(net,device,report)
        if result is None:
            pause()
        gpu_timing=complete_gpu_epoch(device,first_frame,s['frames'],begin_epoch,
                                      train_end,time.monotonic())
        s['history'].append(dict(epoch=s['epoch'],protocol=PROTOCOL,gpu_timing=gpu_timing,**result))
        publish_gpu_timing(s,device,WEB/'gpu-timing.json')
        if result['ade'] is not None and result['ade']<s.get('best',math.inf):
            s['best']=result['ade']
            atomic(ROOT/('best-nav.pt' if (ROOT/'nav-v1'/'summary.json').exists() else 'best-proxy.pt'),dict(arch=VERSION,model=net.state_dict(),stats=s['history'][-1]))
        s.update(epoch=s['epoch']+1,frames=0,slot=0,offset=0,epoch_groups={'scale':0,'expert':0})
        persist()
    assert s['trained']==LIMIT*TOTAL
    report('done')


if __name__=='__main__':
    WEB.mkdir(exist_ok=True)
    manifest=read(ROOT/'manifest.json')
    assert len(manifest['train'])==1811 and manifest['locked']==6
    action,device=sys.argv[1:]
    assert device in ('cpu','cuda')
    {'pilot':pilot,'train':train}[action](device)
