"""Matched CPU training for the core-only, equal-weight and near-priority arms."""
import sys
import time
import numpy as np
import torch
from prepare_metis_extent import ROOT,WEB,CACHE,SHAPE,notify as status,read,atomic_json,digest,jobs,CHECKPOINT
from metis_extent import ExtentModel,ARMS,CELLS,objective

SEED=21225
EPOCHS=6
FIELDS=('grid','ids','h','base','conf','edge','r','pair','w','seen')


def packet(tag,training=True):
    with np.load(CACHE/(tag+'.npz')) as f:
        frames=int(f['stats'][0])
        out={k:torch.from_numpy(f[k]) for k in FIELDS}
        if training:
            out.update(y=torch.from_numpy(f['y']),z=torch.from_numpy(f['z']),
                       labels=torch.from_numpy(np.unpackbits(f['labels']).reshape(frames,*SHAPE,2)))
        return dict(out,frames=frames)


def join(items):
    if len(items)==1:
        return items[0]
    count=offset=0
    rows=[]
    for item in items:
        pair=item['pair'].clone()
        pair[:,:2]+=count
        ids=item['ids']
        rows.append(dict(item,pair=pair,ids=torch.where(ids>=0,ids+offset,ids)))
        count+=len(item['h'])
        offset+=len(item['grid'])*CELLS
    return {k:torch.cat([r[k] for r in rows]) for k in rows[0] if k!='frames'}


def checkpoint(path,obj):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def fit(trial,stream=False):
    torch.set_num_threads(8)
    folder=ROOT/('trial' if trial else 'fit')
    folder.mkdir(exist_ok=True)
    key='trial' if trial else 'train'
    if not trial:
        assert read(ROOT/'pilot-ok.json')['arms']==ARMS
    if stream:
        tags=[e['tag'] for e in jobs('prepare')]
        target=444877
    else:
        index=read(ROOT/('pilot.json' if trial else 'prepare.json'))
        assert index['teacher']==digest(CHECKPOINT)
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
    fetch(tags[0])
    steps=2 if trial else EPOCHS
    arms={}
    for n in ARMS:
        torch.manual_seed(SEED)
        net=ExtentModel().to(memory_format=torch.channels_last)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
        arms[n]=(net,opt,torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001))
    info=dict(epochs=steps,seed=SEED,frames=target,arms=ARMS,teacher=digest(CHECKPOINT),
              params=sum(p.numel() for p in net.parameters()),curves=[],grad={})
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
        total={n:np.zeros(5) for n in ARMS}
        frames=0
        lanes=0
        bs=1 if trial else 2
        for j in range(0,len(order),bs):
            items=[fetch(tag) for tag in order[j:j+bs]]
            batch=join(items)
            count=len(batch['h'])
            frames+=sum(item['frames'] for item in items)
            lanes+=count
            for n,(net,opt,sched) in arms.items():
                opt.zero_grad(set_to_none=True)
                loss,values=objective(net,batch,n)
                loss.backward()
                if epoch==1 and str(n) not in info['grad'] and (batch['z']>=0).any():
                    groups=[net.bev.stem,net.bev.global_pool,net.bev.dense,
                            net.bev.point,net.refine,net.local,net.relation]
                    norms=[float(sum(p.grad.square().sum() for p in m.parameters()).sqrt()) for m in groups]
                    assert min(norms)>0 and np.isfinite(norms).all(),norms
                    info['grad'][str(n)]=norms
                torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
                opt.step()
                total[n]+=values.detach().numpy()*count
            if j%40==0 or frames==target:
                elapsed=round(time.monotonic()-start,1)
                status(key,f'同帧三组联合训练 · 第 {epoch} / {steps} 轮　{frames:,} / {target:,} 帧',
                       **info,processed=frames,epoch=epoch,seconds=elapsed,
                       current={n:(total[n]/lanes).tolist() for n in ARMS})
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
            checkpoint(path,dict(net=net.state_dict(),arm=n,epoch=epoch))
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
    assert state['arm']==n and state['epoch']==epoch
    model=ExtentModel()
    model.load_state_dict(state['net'])
    return model.eval().requires_grad_(False)


if __name__=='__main__':
    assert sys.argv[1] in ('train','trial')
    fit(sys.argv[1]=='trial','stream' in sys.argv)
