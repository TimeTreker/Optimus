"""Paired and standalone proposals. All supervision is confined to the original training list."""
import shutil
import time
import sys
import os
import numpy as np
import torch
from prepare_metis_horizon import ROOT,CACHE,PARENT_RUN,CHECKPOINT,notify,jobs,read,atomic_json,digest,GRAPH
from metis_horizon import WideGraph,SLOTS,core_hint,base_rows,objective,FAR_WEIGHT

SEED=21229
EPOCHS=6
BATCH=96


def packet(tag):
    assert tag.split('-')[0] in ('scale','expert')
    with np.load(CACHE/(tag+'.npz')) as d:
        grid=d['grid']
        key=d['keys']
        target=d['labels']
    with np.load(GRAPH/(tag+'.npz')) as graph:
        hint=core_hint(graph,base_rows(graph,len(grid)))
    return grid,hint,key,target


def collate(bank,rng):
    grid,hint,keys,labels=zip(*bank)
    count=len(np.concatenate(keys))
    start=np.cumsum([0]+[len(v) for v in grid])
    idx=np.concatenate([k+a*SLOTS for k,a in zip(keys,start[:-1])])
    index=rng.permutation(int(start[-1]))
    inverse=np.empty(len(index),'i4')
    inverse[index]=np.arange(len(index))
    dst=inverse[idx//SLOTS]
    idx=dst*SLOTS+idx%SLOTS
    rank=np.argsort(dst,kind='stable')
    n=len(index)
    breaks=np.searchsorted(dst[rank],np.arange(0,n,BATCH))
    marks=np.r_[breaks,count]
    grid=np.concatenate(grid)
    hint=np.concatenate(hint)
    labels=np.concatenate(labels)
    for j,a in enumerate(range(0,n,BATCH)):
        rows=index[a:a+BATCH]
        ii=rank[marks[j]:marks[j+1]]
        yield tuple(torch.from_numpy(v) for v in (grid[rows],hint[rows],(idx[ii]-a*SLOTS).astype('i4'),labels[ii]))


def fit(trial,extend=False,check=None):
    os.nice(3)
    torch.set_num_threads(10)
    torch.manual_seed(SEED)
    first=ROOT/('trial' if trial else 'fit')
    folder=(ROOT/('trial-more' if trial else 'long')) if extend else first
    folder.mkdir(exist_ok=True)
    key='trial' if trial else 'train'
    if extend:
        key+='-more'
    if trial:
        tags=read(ROOT/'pilot.json')['tags']
        frames=read(ROOT/'pilot.json')['counts'][0]
    else:
        assert read(ROOT/'pilot-ok.json')['epochs']>=2
        tags=[e['tag'] for e in jobs('prepare')]
        assert tags==read(PARENT_RUN/'prepare.json')['tags']
        frames=444877
    assert len(set(tags))==len(tags)
    initial=2 if trial else EPOCHS
    steps=(3 if trial else 60) if extend else initial
    model=WideGraph().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.00065 if extend else .0025,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps-initial if extend else steps,eta_min=.00005 if extend else .00018)
    info=dict(seed=SEED,epochs=steps,frames=frames,params=sum(p.numel() for p in model.parameters()),
              teacher=digest(CHECKPOINT),weight=FAR_WEIGHT,curves=[],grad=[])
    if extend:
        info=read(first/'training.json')
        assert len(info['curves'])==initial and info['frames']==frames and info['seed']==SEED
        assert info['teacher']==digest(CHECKPOINT) and info['weight']==FAR_WEIGHT
        info.update(epochs=steps,restart=initial+1,optimizer_restart=True,decoder='spatial')
        for v in info['curves']:
            src=first/("graph-%d.pt"%v['epoch'])
            assert digest(src)==v['sha']
            dst=folder/src.name
            if not dst.exists():
                shutil.copyfile(src,dst)
            assert digest(dst)==v['sha']
        if (folder/'training.json').is_file():
            previous=read(folder/'training.json')
            assert previous['curves'][:initial]==info['curves'] and previous['epochs']==steps
            info=previous
        latest=len(info['curves'])
        f=folder/f'graph-{latest}.pt'
        assert digest(f)==info['curves'][-1]['sha']
        state=torch.load(f,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
        if latest>initial:
            opt.load_state_dict(state['optimizer'])
            sched.load_state_dict(state['schedule'])
            sched.step()
        info['grad']=[]
        if check and latest>initial and latest%6==0 and check(latest):
            return
    start=time.monotonic()-(info['curves'][-1]['seconds'] if info['curves'] else 0.)
    bank={}
    def fetch(t):
        if t not in bank:
            while not (CACHE/(t+'.npz')).is_file():
                assert not (ROOT/'prepare-failed').exists()
                time.sleep(2)
            bank[t]=packet(t)
        return bank[t]
    for epoch in range(len(info['curves'])+1,steps+1):
        rng=np.random.default_rng(SEED+epoch)
        order=tags.copy()
        if epoch>1:
            rng.shuffle(order)
        total=np.zeros(6)
        used=0
        for i in range(0,len(order),4):
            packets=[fetch(t) for t in order[i:i+4]]
            for batch in collate(packets,rng):
                opt.zero_grad(set_to_none=True)
                loss,v=objective(model,*batch)
                loss.backward()
                if not info['grad'] and ((batch[2]%12)<8).any():
                    params=(model.stem,model.context,model.dense,model.direction,model.decoder)
                    info['grad']=[float(sum(p.grad.square().sum() for p in m.parameters()).sqrt()) for m in params]
                    assert np.isfinite(info['grad']).all() and min(info['grad'])>0
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
                opt.step()
                used+=len(batch[0])
                total+=v.detach().numpy()*len(batch[0])
            if i%20==0 or used==frames:
                seconds=round(time.monotonic()-start,1)
                notify(key,f'有向车道与连接候选 · 第 {epoch} / {steps} 轮　{used:,} / {frames:,} 帧',
                       **info,epoch=epoch,processed=used,current=(total/used).tolist(),seconds=seconds)
        assert used==frames and info['grad']
        if not trial:
            while not (ROOT/'prepare.json').exists():
                assert not (ROOT/'prepare-failed').exists()
                time.sleep(2)
            assert read(ROOT/'prepare.json')['tags']==tags
        path=folder/f'graph-{epoch}.pt'
        tmp=path.with_suffix('.tmp')
        state=dict(model=model.state_dict(),epoch=epoch)
        if extend:
            state.update(optimizer=opt.state_dict(),schedule=sched.state_dict())
        torch.save(state,tmp)
        tmp.replace(path)
        info['curves'].append(dict(epoch=epoch,loss=(total/used).tolist(),lr=opt.param_groups[0]['lr'],
                                   seconds=seconds,sha=digest(path)))
        sched.step()
        atomic_json(folder/'training.json',info)
        notify(key,f'已完成第 {epoch} / {steps} 轮　{used:,} 帧',**info,epoch=epoch,processed=used,seconds=seconds)
        if extend and check and epoch%6==0:
            if check(epoch):
                break
    if trial and not extend:
        atomic_json(ROOT/'pilot-ok.json',info)


def restore(folder,epoch):
    book=read(folder/'training.json')
    path=folder/f'graph-{epoch}.pt'
    assert digest(path)==book['curves'][epoch-1]['sha'] and book['teacher']==digest(CHECKPOINT)
    obj=torch.load(path,map_location='cpu',weights_only=True)
    assert obj['epoch']==epoch
    model=WideGraph()
    model.load_state_dict(obj['model'])
    return model.requires_grad_(False).eval()


if __name__=='__main__':
    assert sys.argv[1] in ('train','trial','trial-more')
    fit(sys.argv[1]!='train',extend=sys.argv[1]=='trial-more')
