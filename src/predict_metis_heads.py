"""Causal D-query bank fit and identical sensor replays for frozen A, A+, B, C, D and E."""
from collections import Counter,defaultdict
import select_metis_heads as rank
import sys
import time
from pathlib import Path
import numpy as np
import torch
from lane_graph import batched_graph_loss
import train_metis_head_b as ab
from train_metis_head_b import (WEB, OUT, BASE, PARENT, V3, read, digest, atomic_json, save,
                                groups, source, rows, engine, Samples, encode)
from metis_query_memory import QueryMemory, compact, history_index

ARMS=('base','tuned','point','wide','joint','memory','pooled')
COLUMNS=('query','center','left','right','presence','edges')
SEED=21219
DEVICE='cuda'
BATCH=256
EPOCHS=4


def stage(msg):
    print(msg,flush=True)
    atomic_json(WEB/'stage.json',dict(text=msg))


def load_pair(expanded):
    path=OUT/'expanded' if expanded else OUT
    record=read(path/'ranked.json')
    assert record['audit']==digest(OUT/'audit.json')
    scene,heads,_=engine(expanded,DEVICE)
    if DEVICE=='cpu':
        torch.set_num_threads(16)
    for j,h in enumerate(heads):
        p=path/f"head-{j}-{record['selected'][j]:02}.pt"
        assert digest(p)==record['sha'][j]
        h.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
        h.eval().requires_grad_(False)
    return scene,heads


def poses(key):
    return np.load({'scale':PARENT/'poses.npy','held':PARENT/'poses.npy','dev':PARENT/'poses.npy',
                    'expert':V3/'expert-poses.npy','fresh':BASE/'reserve-poses.npy'}[key],mmap_mode='r')


def context(t,entries):
    starts=np.repeat(np.cumsum([0]+[r['end']-r['begin'] for r in entries])[:-1],
                     [r['end']-r['begin'] for r in entries])
    return history_index(np.asarray(t)[:,[0,4,5,6]],starts)


@torch.no_grad()
def donor_cache(scene,teacher,key,entries,smoke):
    # Cache is in process memory. Raw encoder outputs are never changed on disk.
    dataset=Samples(key,DEVICE)
    ids=rows(entries)
    donors,motion=context(poses(key)[ids],entries)
    cache={}
    labels=[]
    for start in range(0,len(ids),2048):
        here=ids[start:start+2048]
        packet=dataset.take(here)
        labels.append(tuple(t.cpu() for t in packet[-1]))
        for loc in torch.arange(len(here),device=DEVICE).split(BATCH):
            x,y=encode(scene,packet,loc)
            pred=teacher(x,y)
            first=start+int(loc[0])
            for k in COLUMNS:
                if k not in cache:
                    cache[k]=torch.empty((len(ids),*pred[k].shape[1:]),dtype=torch.float16)
                cache[k][first:first+len(loc)].copy_(pred[k])
        if not smoke and start%65536==0:
            stage(f'E · 冻结 D，提取 {key} 历史查询　{start+len(here):,} / {len(ids):,}')
    targets=tuple(torch.cat(p) for p in zip(*labels))
    assert all(torch.isfinite(v[:100].float()).all() for v in cache.values())
    best=cache['presence'].topk(24,dim=1).indices
    return cache,targets,best,torch.from_numpy(donors),torch.from_numpy(motion)


def memory_loss(model,bundle,i,opt=None,compare=None):
    cache,truth,best,donors,motion=bundle
    history=donors[i]
    old={k:cache[k][history[...,None],best[history]].to(DEVICE).float() for k in ('center','presence','query')}
    now={k:v[i].to(DEVICE).float() for k,v in cache.items()}
    with torch.autocast(DEVICE,dtype=torch.bfloat16):
        pred=model(now,old,motion[i].to(DEVICE))
    parts=batched_graph_loss(pred,*(t[i].to(DEVICE) for t in truth),focus_connections=True)
    loss=parts[0]+parts[1]+.65*parts[2]
    if compare is not None:
        counts,ids=compare
        rank.accumulate(counts,{'memory':(pred['center'].cpu().numpy(),pred['presence'].sigmoid().cpu().numpy(),
                         pred['edges'].sigmoid().cpu().numpy()>=.7)},ids[i.numpy()])
    if opt:
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return torch.cat([loss.detach().reshape(1),parts.detach()])


def fit_memory(smoke):
    folder=OUT/'history'
    folder.mkdir(exist_ok=True)
    assert not (folder/'trained.json').exists()
    teacher_hash=digest(OUT/'expanded'/'ranked.json')
    if not smoke:
        assert read(folder/'pilot.json')['parent']==teacher_hash
    scene,(_,d)=load_pair(True)
    parts=groups()
    torch.manual_seed(SEED)
    head=QueryMemory().to(DEVICE)
    opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.003,fused=DEVICE=='cuda')
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00008)
    if smoke:
        src=donor_cache(scene,d,'scale',parts['scale'][:3],True)
        for _ in range(3):
            val=memory_loss(head,src,torch.arange(96),opt)
        assert torch.isfinite(val).all() and head.message[0].weight.grad.abs().sum()>0
        assert not any(p.grad is not None for p in d.parameters())
        from metis_head_fusion import train as fuse
        fuse(parts,{'scale':src},True,DEVICE)
        atomic_json(folder/'pilot.json',dict(parent=teacher_hash,smoke=val.tolist()))
        print('E pilot',val.tolist())
        return
    train={key:donor_cache(scene,d,key,parts[key],False) for key in ('scale','expert','dev')}
    stats=dict(parent=teacher_hash,seed=SEED,train=444877,dev=9598,params=[sum(p.numel() for p in head.parameters())],
               epochs=EPOCHS,selected=[0],curve=[])
    start=time.monotonic()
    stage('E · 训练有里程计约束的历史车道查询，D 的参数保持冻结')
    rank.count,rank.geometry,rank.links=map(ab.data,("lane_count","lane_geometry","lane_links"))
    dev_ids=rows(parts["dev"])
    for epoch in range(1,EPOCHS+1):
        counts=defaultdict(Counter)
        row=dict(epoch=epoch,lr=scheduler.get_last_lr())
        for phase in ('train','dev'):
            update=phase=='train'
            rng=np.random.default_rng(SEED+epoch)
            head.train(update)
            batches=[]
            for k in (('scale','expert') if update else ('dev',)):
                n=len(train[k][2])
                ids=rng.permutation(n) if update else np.arange(n)
                batches.extend((k,torch.from_numpy(ids[j:j+512])) for j in range(0,n,512))
            if update:
                rng.shuffle(batches)
            count=0
            sums=torch.zeros(4,device=DEVICE)
            for j,(k,i) in enumerate(batches):
                with torch.set_grad_enabled(update):
                    sums+=memory_loss(head,train[k],i,opt if update else None,None if update else (counts,dev_ids))*len(i)
                count+=len(i)
                if j%100==0:
                    atomic_json(WEB/'memory.json',dict(stats,current=epoch,phase=phase,seen=count))
            assert count==stats[phase] and torch.isfinite(sums).all()
            row[phase]=[(sums/count).tolist()]
        row["metrics"]=rank.metric(counts["memory"])
        scheduler.step()
        save(folder/f'epoch-{epoch}.pt',head.state_dict())
        row['seconds']=round(time.monotonic()-start,2)
        stats['curve'].append(row)
        stats['selected']=[max(stats['curve'],key=lambda r:r['metrics']['quality'])['epoch']]
        atomic_json(WEB/'memory.json',stats)
        print('memory',row)
    stats['sha']=digest(folder/f"epoch-{stats['selected'][0]}.pt")
    stage('F · 使用 D 的车道查询修正冻结的 V6 地图')
    from metis_head_fusion import train as fuse
    fuse(parts,train,False,DEVICE)
    atomic_json(folder/'trained.json',stats)


def manifests(name,parts):
    if name=='old':
        samples=read(Path('/run5/samples.json'))
        m=np.load('/run5/motion.npy')
        steps=np.load('/mem/steps.npy')
        for k in range(50):
            start=k*100
            clip=samples[start:start+100]
            ids=np.array([r['index'] for r in clip])
            old=np.array([samples[r['previous']]['index'] for r in clip])
            t=np.zeros((100,7))
            t[:,0]=np.arange(100)*.1
            for j in range(1,100):
                _,dx,dy,da=steps[start+j]
                x,y,a=t[j-1,4:]
                t[j,4:]=[x+dx*np.cos(a)-dy*np.sin(a),y+dx*np.sin(a)+dy*np.cos(a),a+da]
            yield f'old-{k}',ids,old,m[start:start+100].copy(),t
        return
    get=source(name)
    old,dx=get('previous'),get('motion')
    t=poses(name)
    for row in parts[name]:
        ids=rows([row])
        prefix='expert' if name=='fresh' else 'path'
        yield prefix+'-'+str(row['index']),ids,old[ids],dx[ids],t[ids]


def stream(scene,heads,memory,src,ids,old,dx,pose):
    # Each call is a new clip or an independent post-blackout sequence.
    history,delta=history_index(pose[:,[0,4,5,6]],np.zeros(len(pose),dtype=int))
    packet=src.take(ids,old,dx,False)
    results={k:[] for k in ARMS}
    bank=[]
    for j in torch.arange(len(ids),device=DEVICE).split(BATCH):
        x,y=encode(scene,packet,j)
        for k,head in zip(ARMS,heads):
            out=head(x,y)
            results[k].append(pack(out))
            if k=='joint':
                bank.append(out)
                # Diagnostic at identical D weights: only replace pointwise reads
                # of the 128 grid by a pooled 64 grid, leaving logits and coarse inputs train-free.
                coarse,fine,(shared,detail)=head.encoder(x,y)
                low=torch.nn.functional.avg_pool2d(detail,2)
                pooled=head.head(x,y,(shared,low),coarse_inputs=(coarse,fine))
                results['pooled'].append(pack(pooled))
    current={k:torch.cat([p[k] for p in bank]) for k in COLUMNS}
    small=compact(current)
    for j in torch.arange(len(ids)).split(BATCH):
        ix=torch.as_tensor(history[j.numpy()],device=DEVICE)
        previous={k:v[ix] for k,v in small.items()}
        now={k:v[j.to(DEVICE)] for k,v in current.items()}
        results['memory'].append(pack(memory(now,previous,torch.as_tensor(delta[j.numpy()],device=DEVICE))))
    return np.stack([np.concatenate(results[k]) for k in ARMS]),current['query'].half().cpu().numpy()


def pack(out):
    from cache_topology_v11 import DT
    values=np.empty(len(out['center']),DT)
    values['center']=out['center'].cpu().numpy()
    values['confidence']=out['presence'].sigmoid().cpu().numpy()
    graph=out['edges'].sigmoid().cpu().numpy()>=.7
    graph&=~np.eye(64,dtype=bool)
    values['edges']=np.packbits(graph,axis=2)
    assert np.isfinite(values['center']).all() and np.isfinite(values['confidence']).all()
    return values


@torch.inference_mode()
def predict():
    parts=groups()
    scene,(a,b)=load_pair(False)
    _,(c,d)=load_pair(True)
    info=read(OUT/'history'/'trained.json')
    assert digest(OUT/'expanded'/'ranked.json')==info['parent']
    file=OUT/'history'/f"epoch-{info['selected'][0]}.pt"
    assert digest(file)==info['sha']
    memory=QueryMemory().eval().requires_grad_(False).to(DEVICE)
    memory.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
    folder=OUT/'predictions'
    folder.mkdir(exist_ok=True)
    start=time.monotonic()
    counts={}
    for name in ('dev','held','fresh','old'):
        src=Samples(name,DEVICE)
        heads=scene.traffic.graph,a,b,c,d
        n=0
        for tag,ids,prev,dx,t in manifests(name,parts):
            # All models see the same sensor features. Occluded branches only store
            # an anchor and restart the encoder on a clean, masked history boundary.
            assert np.all((prev>=ids[0]) & (prev<=ids))
            initial,latent=stream(scene,heads,memory,src,ids,prev,dx,t)
            payload=dict(normal=initial,pose=t,ids=ids,latent=latent)
            for cut in ((30,60) if name=='old' else () if name=='dev' else (30,)):
                j=cut+20
                post=ids[j:j+16]
                prior=prev[j:j+16].copy()
                motion=dx[j:j+16].copy()
                cold=(prior<post[0])|(np.arange(len(prior))<4)
                prior[cold]=post[cold]
                motion[cold]=0.
                assert len(post)==16 and (prior>=post[0]).all() and (prior<=post).all()
                payload[str(cut)],payload['latent'+str(cut)]=stream(scene,heads,memory,src,post,prior,motion,t[j:j+16])
            np.savez(folder/(tag+'.npz'),**payload)
            n+=len(ids)
            if n%3000<len(ids):
                stage(f'同帧预测 · {name}　{n:,} 帧')
        counts[name]=n
    assert list(counts.values())==[9598,9857,12804,5000]
    atomic_json(OUT/'predicted.json',dict(counts=counts,seconds=time.monotonic()-start,
                choices=[digest(p) for p in [OUT/'ranked.json',OUT/'expanded'/'ranked.json',OUT/'history'/'trained.json']]))
    stage('预测完成，正在复核车道几何、连接和遮挡恢复。')


if __name__=='__main__':
    if 'cpu' in sys.argv[1]:
        DEVICE='cpu'
        BATCH=32
    if sys.argv[1] in ('predict','replay-cpu'):
        predict()
    else:
        fit_memory(sys.argv[1].endswith('-pilot'))
