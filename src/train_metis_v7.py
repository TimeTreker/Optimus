"""Training-only cache and supervised correction on the original Town15 split."""
from pathlib import Path
import time
import sys
import multiprocessing as mp
import torch
from torch.nn import functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment
from train_metis_head_b import groups, source, read, digest, atomic_json, OUT, SIX, PARENT, V3
from metis_head_fusion import read_map, ROOT as GRAPH
from metis_map_v4 import axes
from metis_map_v7 import features, MemoryHead, LinkHead, SEED

ROOT=Path('/seven')
WEB=ROOT/'viewer'
EPOCHS=7


def status(s):
    print(s,flush=True)
    atomic_json(WEB/'stage.json',dict(text=s))


def edge_labels(data,pairs,begin,name):
    cnt,geo,links=labels[name]
    q=data['q']
    off=data['offsets']
    ab=pairs[:,:2]
    lo=np.searchsorted(ab[:,0],off)
    y=np.full(len(pairs),-1,'i1')
    for t,(_,at,_) in enumerate(data['counts']):
        if lo[t]==lo[t+1]:
            continue
        i=at+begin
        n=int(cnt[i])
        if n<2:
            continue
        p=q[off[t]:off[t+1]]
        truth=geo[i,:n,0].astype('f4')
        cost=np.linalg.norm(p[:,None]-truth,axis=-1).mean(-1)
        a,b=linear_sum_assignment(cost)
        good=cost[a,b]<=1.8
        index=np.full(len(p),-1)
        index[a[good]]=b[good]
        sl=slice(lo[t],lo[t+1])
        u,v=index[ab[sl]-off[t]].T
        known,edge=links[i,:,:n,:n].astype(bool)
        valid=(u>=0)&(v>=0)&known[u,v]
        y[sl][valid]=edge[u[valid],v[valid]]
    return y


def prepare_clip(job):
    name,entry=job
    assert name in ('scale','expert')
    tag=name+'-'+str(entry['index'])
    data=read_map(name,entry['index'])
    start,end=entry['begin'],entry['end']
    pose=positions[name][start:end]
    assert (data['counts'][:,0]==-1).sum()==len(pose)
    x,p,r,w=features(data,pose)
    # Targets come from the audited training labels after inputs have been constructed.
    t=np.load(GRAPH/(tag+'-targets.npy'))
    local=t[:,:24].reshape(-1,12,2)@axes(data['q'])
    hidden=(data['counts'][:,0]==0).repeat(np.diff(data['offsets']))
    y=np.column_stack([local.reshape(len(x),24),t[:,24:],w,hidden]).astype('f4')
    edge=edge_labels(data,p,start,name)
    valid=edge>=0
    assert np.isfinite(x).all() and np.isfinite(r).all() and np.isfinite(y).all()
    np.savez(folder/(tag+'.npz'),x=x.astype('f2'),y=y,r=r[valid].astype('f2'),z=edge[valid])
    return (tag,len(pose),int((data['counts'][:,0]==0).sum()),len(x),int(valid.sum()),int((edge==1).sum()))


def prepare(pilot):
    global labels,positions,folder
    assert read(GRAPH/'info.json')['upstream']==digest(SIX/'guard'/'policy.json')
    assert read(GRAPH/'info.json')['audit']==digest(OUT/'audit.json')
    assert digest(V3/'expert-poses.npy')==read(V3/'expanded.json')['info']['pose']
    parts=groups()
    folder=ROOT/('tiny' if pilot else 'samples')
    folder.mkdir(exist_ok=True)
    if not pilot:
        assert read(ROOT/'pilot.json')['epochs']==1
    positions={'scale':np.load(PARENT/'poses.npy',mmap_mode='r'),
               'expert':np.load(V3/'expert-poses.npy',mmap_mode='r')}
    labels={n:tuple(source(n)(k) for k in ('lane_count','lane_geometry','lane_links')) for n in positions}
    jobs=[(n,e) for n in positions for e in (parts[n][:4] if pilot else parts[n])]
    stats=[]
    start=time.monotonic()
    with mp.get_context('fork').Pool(4 if pilot else 12) as pool:
        for j,item in enumerate(pool.imap(prepare_clip,jobs)):
            stats.append(item)
            if j%120==0:
                status(f'{"小样本" if pilot else "全量"} · 生成历史车道与连接样本　{j+1} / {len(jobs)} 段　{time.monotonic()-start:.0f} 秒')
    counts=list(map(int,np.array([r[1:] for r in stats]).sum(0)))
    if not pilot:
        assert counts[:3]==[444877,53166,3955219]
    manifest=dict(tags=[r[0] for r in stats],counts=counts,source=digest(GRAPH/'info.json'))
    atomic_json(folder/'index.json',manifest)
    print(counts)
    return folder


def packet(folder,tag):
    with np.load(folder/(tag+'.npz')) as r:
        return [torch.from_numpy(r[k].astype('f4')) for k in ('x','y','r','z')]


def objective(model,x,y):
    pred,logits=model(x)
    target=y[:,:24].view(-1,12,2)
    d,incident,w,masked=y[:,24:].T
    weight=(d<=4.2).float()*(1.+1.6*incident)*(1.+1.8*masked)*(.25+.75*(w>.02).float())
    weight=weight*torch.where(d>2.,.42,1.)
    err=torch.linalg.vector_norm(pred-target,dim=2)
    mean=err.mean(1)
    smooth=F.smooth_l1_loss(pred,target,beta=.45,reduction='none').mean((1,2))
    penalty=(mean-1.).mul(6.).sigmoid()+.55*(mean-.5).mul(8.).sigmoid()
    reg=smooth+.16*err[:,[0,-1]].mean(1)+.23*penalty
    loss=(reg*weight).sum()/weight.sum().clamp_min(1)
    return loss+.10*F.binary_cross_entropy_with_logits(logits,(d<=1.).float())


def train(pilot):
    torch.set_num_threads(5)
    torch.manual_seed(SEED)
    folder=prepare(True) if pilot else ROOT/'samples'
    index=read(folder/'index.json')
    assert index['source']==digest(GRAPH/'info.json')
    steps=1 if pilot else EPOCHS
    status('加载训练分片，核对里程计与车道标签')
    rows=[packet(folder,tag) for tag in index['tags']]
    x,y,r,z=[torch.cat(ts) for ts in zip(*rows)]
    del rows
    assert len(x)==index['counts'][2] and len(r)==index['counts'][3]
    m=MemoryHead(x.shape[1])
    e=LinkHead(r.shape[1])
    params=[*m.parameters(),*e.parameters()]
    opt=torch.optim.AdamW(params,lr=.002,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00016)
    stats=dict(seed=SEED,epochs=steps,counts=index['counts'],curves=[],dims=[x.shape[1],r.shape[1]],
               params=sum(t.numel() for t in params),cache=digest(folder/'index.json'))
    start=time.monotonic()
    for ep in range(1,steps+1):
        status(f'{"小样本" if pilot else "训练"} · 第 {ep} / {steps} 轮')
        losses=[]
        for source_x,target,net in ((x,y,m),(r,z,e)):
            total=0.
            for idx in torch.randperm(len(target)).split(8192):
                a,b=source_x[idx],target[idx]
                opt.zero_grad(set_to_none=True)
                if net is m:
                    loss=objective(m,a,b)
                else:
                    risk=F.binary_cross_entropy_with_logits(e(a),b,reduction='none')
                    loss=(risk*(1.+2.*(1.-a[:,2]))).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
                opt.step()
                total+=float(loss.detach())*len(b)
            losses.append(total/len(target))
        path=ROOT/('pilot.pt' if pilot else f'epoch-{ep}.pt')
        torch.save(dict(geo=m.state_dict(),link=e.state_dict()),path)
        stats['curves'].append(dict(epoch=ep,lr=opt.param_groups[0]['lr'],loss=losses,sha=digest(path),
                                    seconds=round(time.monotonic()-start,2)))
        schedule.step()
        print(ep,losses,stats['curves'][-1]['seconds'])
        atomic_json(WEB/('pilot.json' if pilot else 'training.json'),stats)
    atomic_json(ROOT/('pilot.json' if pilot else 'trained.json'),stats)
    status('小样本训练完成' if pilot else '训练完成，等待开发集独立选模')


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare(False)
    else:
        train(sys.argv[1]=='pilot')
