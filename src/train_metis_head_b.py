"""Town15 frozen sensor data for the controlled lane head experiment."""
import sys
import time
from pathlib import Path
import numpy as np
import torch
from prepare_fusion5k import base_scene, ARCH, SOURCE, read, atomic_json, digest
from prepare_metis_v4 import V3, PARENT, WEB, OUT
from cache_topology_v11 import data
from extend_metis_v3 import array

BASE = Path('/baseline')
SIX = Path('/six')
SEED = 21218


def groups():
    origin = read(PARENT/'split.json')
    extra = read(V3/'expanded.json')
    audit = read(BASE/'audit.json')
    assert digest(PARENT/'split.json') == audit['summary']['origin']['split']
    assert digest(PARENT/'poses.npy') == audit['summary']['origin']['poses']
    assert digest(SOURCE)==extra['info']['source']==origin['summary']['source']
    assert len(read(Path('/locks.json'))['sites'])==6
    for cfg in (extra['info'],audit['summary'],origin['summary']):
        assert cfg['nearest']>=68 and cfg['locked']==6
    assert not ({r['index'] for r in extra['extra']} & {r['index'] for r in audit['reserve']})
    parts = {k:[dict(v,index=i) for i,v in enumerate(origin['routes']) if v['split']==s]
             for k,s in [('scale',1),('dev',2),('held',3)]}
    parts.update(expert=extra['extra'],fresh=audit['reserve'])
    assert len(parts['scale'])==1452 and len(parts['expert'])==359
    return parts


def rows(entries):
    return np.concatenate([np.arange(r['begin'],r['end'],dtype='i8') for r in entries])


def source(name):
    return array if name in ('expert','fresh') else data


def audit():
    parts = groups()
    WEB.mkdir(exist_ok=True)
    summary = {}
    for k,entries in parts.items():
        indices = rows(entries)
        get = source(k)
        prev = get('previous')
        for e in entries:
            start,end = e['begin'],e['end']
            assert ((prev[start:end]>=start)&(prev[start:end]<=np.arange(start,end))).all()
        assert get('bev').shape[1:]==(24,32,32)
        assert get('detail').shape[1:]==(12,64,64)
        summary[k] = dict(records=len(entries),frames=len(indices),
                          max_lanes=int(get('lane_count')[indices].max()))
    assert [summary[k]['frames'] for k in ('scale','expert','dev','held','fresh')]==[321046,123831,9598,9857,12804]
    scene,_=base_scene()
    cfg=scene.traffic.graph.config
    assert scene.traffic.graph.decode_thresholds==dict(lane_threshold=.35,edge_threshold=.7)
    assert cfg['queries']==64 and cfg['points']==12 and scene.traffic.readout_gain==.25
    info=dict(groups=summary,source=digest(SOURCE),split=digest(PARENT/'split.json'),
              extra=digest(V3/'expanded.json'),guard=digest(BASE/'audit.json'),config=cfg,locked=6)
    atomic_json(OUT/'audit.json',info)
    print(info)


def warm():
    parts = groups()
    start=time.monotonic()
    for keys in [('scale','dev'),('expert',)]:
        get=source(keys[0])
        ids=np.sort(np.concatenate([rows(parts[k]) for k in keys]))
        for key in ('lane_geometry','lane_links','bev','detail'):
            x=get(key)
            a=x.reshape(len(x),-1)
            # Touch the training/development pages in physical order on the data disk.
            for j in range(0,len(ids),2048):
                _=a[ids[j:j+2048],::4096//x.itemsize].copy()
            print('cached',keys,key,round(time.monotonic()-start,1))


from copy import deepcopy
from torch.nn import functional as F
from lane_graph import batched_graph_loss
from metis_head_b import PointLaneHead,ExpandedHead
from train_metis_v3 import save

BATCH=256
EPOCHS=6


class Samples:
    def __init__(self,key,device="cuda"):
        self.device=device
        get=source(key)
        self.a={k:get(k) for k in ('bev','detail','motion','previous','lane_geometry','lane_count','lane_links')}
        self.key=key

    def take(self,ids,previous=None,motion=None,labels=True):
        a=self.a
        prev=a['previous'][ids] if previous is None else previous
        both,inv=np.unique(np.r_[prev,ids],return_inverse=True)
        buf=lambda x:torch.from_numpy(np.ascontiguousarray(x)).to(self.device,non_blocking=True)
        bi=buf(inv.reshape(2,len(ids)).T)
        x=buf(a['bev'][both])
        fine=buf(a['detail'][both])
        dx=buf(a['motion'][ids] if motion is None else motion).float()
        truth=None
        if labels:
            n=buf(a['lane_count'][ids].astype('i8'))
            geom=buf(a['lane_geometry'][ids,:32]).float()
            links=buf(a['lane_links'][ids,:,:32,:32]).bool()
            truth=(geom,links[:,0],links[:,1],n,torch.ones_like(n,dtype=torch.bool))
        return bi,x,fine,dx,truth


@torch.no_grad()
def encode(scene,packet,idx):
    ix,x,fine,dx,_=packet
    pair=ix[idx]
    shared,detail=scene.encoder.align_bev_history(x[pair].float(),fine[pair].float(),dx[idx],use_odometry_prior=True)
    hidden=shared+scene.traffic.readout_gain*scene.traffic.fusion(torch.cat([shared,F.avg_pool2d(detail,2)],1))
    return hidden,detail


def engine(expanded=False,device="cuda"):
    assert read(OUT/'audit.json')['source']==digest(SOURCE)
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    torch.backends.mha.set_fastpath_enabled(False)
    scene,_=base_scene()
    scene.eval().requires_grad_(False).to(device)
    a=deepcopy(scene.traffic.graph).requires_grad_(True)
    b=PointLaneHead(scene.traffic.graph).to(device).requires_grad_(True)
    fast=[p for n,p in b.named_parameters() if not n.startswith('coarse.')]
    opt=torch.optim.AdamW([dict(params=a.parameters(),lr=2.e-5),
                           dict(params=b.coarse.parameters(),lr=2.e-5),
                           dict(params=fast,lr=3.e-4)],weight_decay=.005,fused=device=="cuda")
    if expanded:
        # Independent branches start with exactly the same weights and encoder.
        a,b=ExpandedHead(a).to(device),ExpandedHead(b).to(device)
        b.encoder.load_state_dict(a.encoder.state_dict())
        opt.add_param_group(dict(params=list(a.encoder.parameters())+list(b.encoder.parameters()),lr=2.e-4))
        torch.manual_seed(SEED+1)
    return scene,(a,b),opt


def objective(head,x,y,truth):
    with torch.autocast(x.device.type,dtype=torch.bfloat16):
        out=head(x,y)
    parts=batched_graph_loss(out,*truth,focus_connections=True)
    total=parts[0]+parts[1]+.65*parts[2]
    return total,torch.cat([total.detach().reshape(1),parts.detach()])


def step(models,packet,idx,opt=None):
    scene,heads=models
    x,y=encode(scene,packet,idx)
    truth=tuple(t[idx] for t in packet[-1])
    losses=[]
    if opt:
        opt.zero_grad(set_to_none=True)
    for head in heads:
        loss,info=objective(head,x,y,truth)
        if opt:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        losses.append(info)
    if opt:
        opt.step()
    return torch.stack(losses)


def pilot(expanded=False):
    parts=groups()
    scene,heads,opt=engine(expanded)
    rows1=rows(parts['scale'][:4])
    packet=Samples('scale').take(rows1[:BATCH*3])
    idx=torch.arange(BATCH,device='cuda')
    print('device',torch.cuda.get_device_name(0),'sizes',[sum(p.numel() for p in h.parameters()) for h in heads])
    with torch.no_grad():
        x,y=encode(scene,packet,idx[:16])
        a,b=[h.eval()(x,y) for h in heads]
        for key in ('presence','center','left','right','edges'):
            torch.testing.assert_close(a[key],b[key])
        v11=np.load('/v11/raw.npy',mmap_mode='r')
        err=float(np.max(np.abs(a['center'].cpu().numpy()-v11['center'][rows1[:16]])))
        print('frozen error',err,x.shape,y.shape)
        assert err<.02
    for head in heads:
        head.train()
    t=time.monotonic()
    for j in range(12):
        z=step((scene,heads),packet,idx+BATCH*(j%3),opt)
        if j==2:
            torch.cuda.synchronize()
            t=time.monotonic()
    assert all(p.grad is None and not p.requires_grad for p in scene.parameters())
    assert torch.isfinite(z).all()
    decoder=heads[1].head if expanded else heads[1]
    if expanded:
        for h in heads:
            assert h.encoder.lift.weight.grad.abs().sum()>0
            assert h.encoder.temporal_gate.weight.grad.abs().sum()>0
    for layer in decoder.stages:
        assert layer.local[0].weight.grad.abs().sum()>0 and layer.query.weight.grad.abs().sum()>0
    assert decoder.pair[-1].weight.grad.abs().sum()>0
    took=time.monotonic()-t
    stats=dict(check=digest(OUT/'audit.json'),batch=BATCH,frames=3*BATCH,loss=z.cpu().tolist(),frozen_error=err,
               throughput=round(BATCH*9/took),memory=int(torch.cuda.max_memory_allocated()/1e6))
    print(stats)
    atomic_json(OUT/('pilot-cd.json' if expanded else 'pilot.json'),stats)



def blocks(groups_by_name,keys):
    batches=[]
    for k in keys:
        ids=rows(groups_by_name[k])
        for start in range(0,len(ids),2048):
            batches.append((k,ids[start:start+2048]))
    return batches


def fit(expanded=False):
    directory=OUT/'expanded' if expanded else OUT
    directory.mkdir(exist_ok=True)
    progress_path=WEB/('training-cd.json' if expanded else 'training.json')
    assert read(OUT/('pilot-cd.json' if expanded else 'pilot.json'))['check']==digest(OUT/'audit.json')
    assert not (directory/'trained.json').exists()
    parts=groups()
    scene,heads,opt=engine(expanded)
    datasets={k:Samples(k) for k in ('scale','expert','dev')}
    training=blocks(parts,('scale','expert'))
    validation=blocks(parts,('dev',))
    progress=dict(batch=2*BATCH,epochs=EPOCHS,seed=SEED,params=[sum(p.numel() for p in h.parameters()) for h in heads],
                  audit=digest(OUT/'audit.json'),train=444877,dev=9598,curve=[],selected=[0,0])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=2.e-6)
    resume=directory/'resume.pt'
    if resume.exists():
        prior=torch.load(resume,map_location='cpu',weights_only=True)
        assert prior['run']['audit']==progress['audit']
        progress=prior['run']
        for h,s in zip(heads,prior['heads']):
            h.load_state_dict(s)
        opt.load_state_dict(prior['optimizer'])
        schedule.load_state_dict(prior['schedule'])
        torch.cuda.set_rng_state(prior['gpu_rng'])
    start=time.monotonic()
    for ep in range(len(progress['curve'])+1,EPOCHS+1):
        rng=np.random.default_rng(SEED+ep)
        lr=schedule.get_last_lr()
        stage=dict(epoch=ep,lr=lr)
        for update in (True,False):
            phase='train' if update else 'dev'
            batches=training if update else validation
            order=rng.permutation(len(batches)) if update else range(len(batches))
            for h in heads:
                h.train(update)
            totals=torch.zeros((2,4),device='cuda')
            n=0
            for j,k in enumerate(order):
                name,ids=batches[k]
                packet=datasets[name].take(ids)
                perm=torch.as_tensor(rng.permutation(len(ids)) if update else np.arange(len(ids)),device='cuda')
                for idx in perm.split(2*BATCH):
                    with torch.set_grad_enabled(update):
                        metrics=step((scene,heads),packet,idx,opt if update else None)
                    totals+=metrics*len(idx)
                    n+=len(idx)
                if j%20==0 or j+1==len(order):
                    avg=(totals/n).cpu().tolist()
                    print(ep,phase,n,[round(x[0],5) for x in avg],round(time.monotonic()-start,1))
                    atomic_json(progress_path,dict(progress,current=ep,phase=phase,seen=n,avg=avg))
            assert n==progress[phase] and torch.isfinite(totals).all()
            stage[phase]=(totals/n).cpu().tolist()
        stage['seconds']=round(time.monotonic()-start,2)
        progress['curve'].append(stage)
        schedule.step()
        for arm,head in enumerate(heads):
            target=directory/f'head-{arm}-{ep:02}.pt'
            save(target,head.state_dict())
            progress['selected'][arm]=min(progress['curve'],key=lambda row:row['dev'][arm][0])['epoch']
        save(resume,dict(run=progress,heads=[h.state_dict() for h in heads],optimizer=opt.state_dict(),
                         schedule=schedule.state_dict(),gpu_rng=torch.cuda.get_rng_state()))
        atomic_json(progress_path,progress)
        print('selected',progress['selected'])
    assert all(p.grad is None for p in scene.parameters())
    progress['sha']=[digest(directory/f'head-{a}-{ep:02}.pt') for a,ep in enumerate(progress['selected'])]
    atomic_json(directory/'trained.json',progress)
    atomic_json(progress_path,progress)


if __name__=='__main__':
    {'warm':warm,'audit':audit,'pilot':pilot,'train':fit,'pilot-cd':lambda:pilot(True),'train-cd':lambda:fit(True)}[sys.argv[1]]()
