"""Train native MetisBEV and the directed lane decoder jointly, on CPU."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from prepare_metis_native import CACHE, ROOT, WEB, status, SIZES, inventory, read, atomic_json, digest, GRAPH
from metis_native import NativeLaneModel, losses

SEED=21223
EPOCHS=8
FIELDS=('context','x','pair','r','y','z','grid128','grid256')


def packet(tag):
    with np.load(CACHE/(tag+'.npz')) as f:
        return {k:torch.from_numpy(f[k]) for k in FIELDS}|{'frames':int(f['sizes'][0])}


def join(items):
    result={}
    offset=0
    pairs=[]
    for item in items:
        p=item['pair'].clone()
        p[:,:2]+=offset
        pairs.append(p)
        offset+=len(item['x'])
    for key in FIELDS:
        result[key]=torch.cat(pairs if key=='pair' else [v[key] for v in items])
    return result


def inputs(batch,n):
    return (batch[f'grid{n}'],batch['context'],batch['x'],batch['pair'],batch['r'])


def checkpoint(path,obj):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def fit(trial,stream=False):
    torch.set_num_threads(7)
    folder=ROOT/('trial' if trial else 'fit')
    folder.mkdir(exist_ok=True)
    key='trial' if trial else 'train'
    if not trial:
        assert read(ROOT/'pilot-ok.json')['sizes']==list(SIZES)
    if stream:
        tags=[e['tag'] for e in inventory() if e['name'] in ('scale','expert')]
        target=444877
    else:
        index=read(ROOT/('pilot.json' if trial else 'prepare.json'))
        assert index['source']==digest(GRAPH/'info.json')
        tags=index['tags']
        target=index['counts'][0]
    start=time.monotonic()
    bank={}
    def fetch(tag):
        if tag not in bank:
            while stream and not (CACHE/(tag+'.npz')).exists():
                assert not (ROOT/'prepare-failed').exists(), 'sensor preparation failed'
                time.sleep(3)
            bank[tag]=packet(tag)
        return bank[tag]
    first=fetch(tags[0])
    dims=[first[k].shape[1] for k in ('x','r')]
    steps=3 if trial else EPOCHS
    arms={}
    for n in SIZES:
        torch.manual_seed(SEED)
        net=NativeLaneModel(n,*dims)
        opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.01)
        arms[n]=(net,opt,torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001))
    info=dict(epochs=steps,seed=SEED,frames=target,dims=dims,sizes=list(SIZES),
              params=[sum(p.numel() for p in m.parameters()) for m in (net.bev,net.head)],curves=[],grad={})
    weights=torch.tensor([1.,.10,.22])
    for epoch in range(1,steps+1):
        order=list(tags)
        rng=np.random.default_rng(SEED+epoch)
        if epoch==1:
            # Deterministic bounded shuffle while the disk reader is still producing shards.
            for i in range(0,len(tags),10):
                order[i:i+10]=rng.permutation(tags[i:i+10]).tolist()
        else:
            rng.shuffle(order)
        elapsed=0.
        total={n:np.zeros(3) for n in SIZES}
        frames=0
        lanes=0
        bs=1 if trial else 2
        for j in range(0,len(order),bs):
            items=[fetch(tag) for tag in order[j:j+bs]]
            batch=join(items)
            count=len(batch['x'])
            frames+=sum(item['frames'] for item in items)
            lanes+=count
            for n,(net,opt,sched) in arms.items():
                opt.zero_grad(set_to_none=True)
                prediction=net(*inputs(batch,n))
                values=losses(prediction,batch['y'],batch['z'],batch['r'])
                loss=weights@values
                loss.backward()
                if epoch==1 and str(n) not in info['grad'] and (batch['z']>=0).any():
                    groups=[net.bev.sensor,net.bev.temporal,net.bev.context,net.bev.fusion,
                            net.head.geometry,net.head.local,net.head.confidence,net.head.directed]
                    norms=[float(sum(p.grad.square().sum() for p in m.parameters()).sqrt()) for m in groups]
                    assert min(norms)>0 and np.isfinite(norms).all(),norms
                    info['grad'][str(n)]=norms
                torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
                opt.step()
                total[n]+=values.detach().numpy()*count
            if j%40==0 or frames==target:
                elapsed=round(time.monotonic()-start,1)
                status(key,f'双网格联合训练 · 第 {epoch} / {steps} 轮　{frames:,} / {target:,} 帧',
                       **info,processed=frames,epoch=epoch,seconds=elapsed,
                       current={n:(total[n]/lanes).tolist() for n in SIZES})
        assert frames==target and len(info['grad'])==len(arms)
        if not trial:
            while stream and not (ROOT/'prepare.json').exists():
                assert not (ROOT/'prepare-failed').exists()
                time.sleep(2)
            index=read(ROOT/'prepare.json')
            assert tags==index['tags'] and index['counts'][:2]==[frames,lanes]
        row=dict(epoch=epoch,seconds=elapsed,loss={},sha={},lr=opt.param_groups[0]['lr'])
        for n,(net,opt,sched) in arms.items():
            path=folder/f'{n}-{epoch}.pt'
            checkpoint(path,dict(net=net.state_dict(),size=n,dims=dims,epoch=epoch))
            row['loss'][str(n)]=(total[n]/lanes).tolist()
            row['sha'][str(n)]=digest(path)
            sched.step()
        info['curves'].append(row)
        print(row)
        atomic_json(folder/'training.json',info)
        status(key,f'已完成第 {epoch} / {steps} 轮　{frames:,} 帧',**info,processed=frames,epoch=epoch,seconds=elapsed)
    if trial:
        atomic_json(ROOT/'pilot-ok.json',info)


def restore(folder,n,epoch):
    rec=read(folder/'training.json')
    path=folder/f'{n}-{epoch}.pt'
    assert digest(path)==rec['curves'][epoch-1]['sha'][str(n)]
    state=torch.load(path,weights_only=True,map_location='cpu')
    assert state['size']==n and state['epoch']==epoch
    model=NativeLaneModel(n,*state['dims'])
    model.load_state_dict(state['net'])
    return model.eval().requires_grad_(False)


if __name__=='__main__':
    assert sys.argv[1] in ('train','trial')
    fit(sys.argv[1]=='trial','stream' in sys.argv)
