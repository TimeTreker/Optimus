"""One 18-epoch CPU run on disjoint Town15 paths. Targets are used only for supervision/scoring."""
import sys
import time
import math
import multiprocessing as mp
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from topology_v5_data import OUT, read, atomic_json, digest
from cache_topology_v11 import data
from train_fusion5k import save
from refit_topology_v11 import LaneRefit, DIM, SUPPORT, align, pair_input, LIMIT, LO, HI

WEB = OUT/'viewer'
FEAT = OUT/'features'
SEED = 151221
EPOCHS = 18
WIDTH = DIM+48+2
BLOCK = 3072
BATCH = 8192


def bind():
    global raw,geometry,links,count,previous,motion,split
    raw = np.load(OUT/'raw.npy',mmap_mode='r')
    geometry,links,count,previous,motion = map(data,('lane_geometry','lane_links','lane_count','previous','motion'))
    split = np.load(OUT/'split.npy')
    torch.set_num_threads(1)


def observation(i):
    obs = raw[i]
    ids = np.flatnonzero(obs['confidence']>=.35)
    q = obs['center'][ids]
    conf = obs['confidence'][ids]
    edges = np.unpackbits(obs['edges'][ids],axis=-1)[:,ids].astype(bool)
    before = previous[i]
    assert before<=i and split[before]==split[i]!=0
    ref = raw[before]
    old = (ref['confidence']>=.35)&(before<i)
    hist = align(ref['center'][old],motion[i])
    x = pair_input(q,conf,edges,hist,ref['confidence'][old])
    return q,x,edges


def truth(i):
    n = int(count[i])
    return geometry[i,:n,0].astype('f4'),links[i,0,:n,:n]&links[i,1,:n,:n]


def match(q,y):
    distances = np.linalg.norm(q[:,None]-y[None],axis=-1).mean(-1)
    a,b = linear_sum_assignment(distances)
    return a,b,distances[a,b]


def sample(i):
    q,x,edges = observation(i)
    y,positive = truth(i)
    a,b,d = match(q,y)
    valid = d<=1.55
    keep,ref = a[valid],b[valid]
    # Retain the strongest unmatched prediction as a negative for localization confidence.
    # A completely empty decode has no evidence, so it contributes no optimizer sample.
    left = np.ones(len(q),bool)
    left[keep] = False
    if left.any():
        hard = int(np.where(left,x[:,60],-1).argmax())
        ids = np.append(keep,hard)
    else:
        ids = keep
    n = len(keep)
    pack = np.zeros((len(ids),WIDTH),'f4')
    pack[:,:DIM] = x[ids]
    pack[:,DIM:DIM+24] = q[ids].reshape(len(ids),24)
    pack[:n,DIM+24:DIM+48] = y[ref].reshape(n,24)
    pack[:n,-2] = 1
    pack[:n,-1] = d[valid]<=1.
    pair = np.argwhere(edges[np.ix_(keep,keep)] & positive[np.ix_(ref,ref)]).astype('i4')
    return pack,pair


def shard(job):
    k,indices = job
    path = FEAT/('block-%04d.npz'%k)
    record = path.with_suffix('.json')
    if record.exists():
        stats = read(record)
        assert stats['sha']==digest(path)
        return stats
    rows,pairs,frame = [],[],[]
    active = directed = positive = n = hits = 0
    for i in indices:
        r,e = sample(i)
        frame.append(np.full(len(r),i,'i4'))
        active += int(((r[:,-2]>0)&(r[:,SUPPORT]>0).any(1)).any())
        directed += int(len(e)>0)
        positive += int(r[:,-2].sum()>0)
        hits += int(bool(len(r)))
        rows.append(r)
        pairs.append(e+n)
        n += len(r)
    features = np.concatenate(rows)
    assert np.isfinite(features).all()
    edge = np.concatenate(pairs)
    frames = np.concatenate(frame)
    assert len(edge)==0 or np.all(frames[edge[:,0]]==frames[edge[:,1]])
    file = path.with_suffix('.tmp')
    with file.open('wb') as f:
        np.savez(f,features=features,edges=edge,frame=frames)
    file.replace(path)
    result = dict(file=path.name,split=int(split[indices[0]]),frames=len(indices),used=hits,positive=positive,
                  supported=active,directed=directed,rows=n,links=len(edge),sha=digest(path))
    atomic_json(record,result)
    return result


def features():
    FEAT.mkdir(exist_ok=True)
    bind()
    ready = read(OUT/'encoded.json')
    assert ready['identity']['split']==digest(OUT/'split.json')
    valid = np.flatnonzero(split)
    jobs = []
    for part in (1,2,3):
        ids = np.flatnonzero(split==part)
        for j in range(0,len(ids),BLOCK):
            jobs.append((len(jobs),ids[j:j+BLOCK]))
    jobs.sort(key=lambda t:t[1][-1])
    parts = []
    with mp.get_context('fork').Pool(7) as pool:
        pending = []
        while jobs or pending:
            done = read(OUT/'encoded.json')['done']
            cutoff = valid[done-1]
            # Every block depends only on the completed prefix, including its past.
            while jobs and jobs[0][1][-1]<=cutoff and len(pending)<14:
                pending.append(pool.apply_async(shard,(jobs.pop(0),)))
            if pending:
                parts.append(pending.pop(0).get())
                n = sum(z['frames'] for z in parts)
                atomic_json(WEB/'features.json',dict(done=n,total=len(valid)))
                if len(parts)%8==0:
                    print('paired',n,len(valid),flush=True)
            else:
                time.sleep(3)
    totals = {str(k):{name:sum(v[name] for v in parts if v['split']==k)
                    for name in ('frames','used','positive','supported','directed','rows','links')}
              for k in (1,2,3)}
    print(totals)
    assert totals['1']['used']>=300000
    assert [totals[str(k)]['frames'] for k in (1,2,3)]==np.bincount(split)[1:].tolist()
    atomic_json(OUT/'features.json',dict(identity=ready['identity'],parts=parts,totals=totals))


def objective(net,rows,edges):
    x = rows[:,:DIM]
    q,y = rows[:,DIM:DIM+48].reshape(-1,2,12,2).unbind(1)
    delta,logit = net(x)
    cand = torch.clamp(q+delta,q.new_tensor(LO),q.new_tensor(HI))
    mask = x[:,SUPPORT]
    cand = torch.where(mask[:,:,None]>0,cand,q)
    dist = torch.linalg.vector_norm(cand-y,dim=-1).mean(1)
    close = ((.5-dist)/.07).sigmoid()
    hit = ((1.-dist)/.09).sigmoid()
    positive = rows[:,-2]
    active = positive*(mask.sum(1)>0)
    point = F.smooth_l1_loss(cand,y,beta=.16,reduction='none').mean(2)
    local = (point*mask*positive[:,None]).sum()/(mask*positive[:,None]).sum().clamp_min(1.)
    denom = active.sum().clamp_min(1.)
    half = ((1.-close)*active).sum()/denom
    one = ((1.-hit)*active).sum()/denom
    u,v = edges.T
    available = torch.maximum(active[u],active[v])
    gap = F.smooth_l1_loss(cand[u,-1]-cand[v,0],y[u,-1]-y[v,0],beta=.2,reduction='none').mean(1)
    pair = ((1.-hit[u]*hit[v]+.15*gap)*available).sum()/available.sum().clamp_min(1.)
    calibration = F.binary_cross_entropy_with_logits(logit,rows[:,-1])
    total = local+.32*half+.18*one+.22*pair+.08*calibration
    out = torch.stack((total,local,half,one,pair,calibration)).detach()
    return total,out,dist.detach()


def smoke():
    # Forward/backward on real observations. No optimizer update and no extra warm-up epoch.
    bind()
    ids = np.flatnonzero(split==1)[:320]
    assert ids[-1]<np.flatnonzero(split)[read(OUT/'encoded.json')['done']-1]+1
    rows,pairs = [],[]
    n = 0
    for i in ids:
        r,p = sample(i)
        rows.append(r)
        pairs.append(p+n)
        n += len(r)
    r,e = torch.from_numpy(np.concatenate(rows)),torch.from_numpy(np.concatenate(pairs)).long()
    net = LaneRefit()
    loss,_,_ = objective(net,r,e)
    loss.backward()
    assert torch.isfinite(loss) and net.net[-1].weight.grad.abs().sum()>0
    assert all(torch.isfinite(v.grad).all() for v in net.parameters())
    with torch.no_grad():
        net.net[-1].bias.fill_(2.)
        delta,_ = net(r[:,:DIM])
        assert not delta[r[:,SUPPORT]==0].count_nonzero() and delta.norm(dim=2).max()<=LIMIT
    m = dict(frames=len(ids),rows=len(r),pairs=len(e),loss=loss.item(),steps=0)
    print(m)
    atomic_json(OUT/'smoke.json',m)


def batches(source,k):
    # Shuffle complete batches between steps, never split the endpoints of an edge.
    frames = []
    groups = []
    for part in source['parts']:
        if part['split']!=k:
            continue
        path = FEAT/part['file']
        assert digest(path)==part['sha']
        with np.load(path) as d:
            x = torch.from_numpy(d['features'])
            e = torch.from_numpy(d['edges']).long()
            ids = d['frame']
        assert np.all(np.diff(ids)>=0)
        frames.append(ids)
        lo = 0
        while lo<len(ids):
            hi = int(np.searchsorted(ids,ids[min(lo+BATCH-1,len(ids)-1)],side='right'))
            take = (e[:,0]>=lo)&(e[:,0]<hi)
            pairs = e[take]-lo
            assert ((pairs>=0)&(pairs<hi-lo)).all()
            groups.append((x[lo:hi].contiguous(),pairs))
            lo = hi
    ids = np.unique(np.concatenate(frames))
    assert (np.load(OUT/'split.npy')[ids]==k).all()
    assert len(ids)==source['totals'][str(k)]['used']
    assert sum(len(e) for x,e in groups)==source['totals'][str(k)]['links']
    return groups,len(ids)


@torch.no_grad()
def evaluate(net,groups):
    net.eval()
    total = half = edges = n = 0
    for x,e in groups:
        loss,_,d = objective(net,x,e)
        total += float(loss)*len(x)
        n += len(x)
        half += int(((d<=.5)&(x[:,-2]>0)).sum())
        edges += int((d[e]<=1.).all(1).sum())
    return dict(val=total/n,half=half,edges=edges)


def train():
    assert read(OUT/'smoke.json')['steps']==0
    source = read(OUT/'features.json')
    assert source['identity']==read(OUT/'encoded.json')['identity']
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    net = LaneRefit()
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    groups,nfit = batches(source,1)
    validation,nval = batches(source,2)
    assert nfit>=300000
    record = dict(signature=digest(OUT/'features.json'),seed=SEED,epochs=EPOCHS,
                  params=sum(v.numel() for v in net.parameters()),counts=source['totals'],
                  frames=nfit,validation=nval,baseline=evaluate(net,validation),
                  history=[],best=0,complete=False)
    print('init',record,flush=True)
    path = OUT/'resume.pt'
    if path.exists():
        state = torch.load(path,map_location='cpu',weights_only=True)
        assert state['record']['signature']==record['signature']
        record = state['record']
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
    history = record['history']
    best = min([v['val'] for v in history],default=math.inf)
    for epoch in range(len(history)+1,EPOCHS+1):
        start = time.monotonic()
        lr = .00008+.00192*(1+math.cos(math.pi*(epoch-1)/(EPOCHS-1)))/2
        for pg in opt.param_groups:
            pg['lr']=lr
        net.train()
        sums = np.zeros(6)
        items = 0
        for j in np.random.default_rng(SEED+epoch).permutation(len(groups)):
            x,e = groups[j]
            opt.zero_grad(set_to_none=True)
            loss,terms,_ = objective(net,x,e)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            opt.step()
            sums += terms.numpy()*len(x)
            items += len(x)
        assert items==source['totals']['1']['rows'] and np.isfinite(sums).all()
        val = evaluate(net,validation)
        assert math.isfinite(val['val'])
        row = dict(epoch=epoch,frames=nfit,items=items,steps=len(groups),lr=lr,
                   seconds=time.monotonic()-start,**val,
                   **dict(zip(('loss','local','halfLoss','one','pair','calibration'),(sums/items).tolist())))
        history.append(row)
        if val['val']<best:
            best = val['val']
            record['best'] = epoch
            save(OUT/f'candidate-{epoch:02d}.pt',dict(net=net.state_dict(),epoch=epoch,signature=record['signature']))
        save(path,dict(model=net.state_dict(),optimizer=opt.state_dict(),record=record))
        atomic_json(OUT/'training.json',record)
        atomic_json(WEB/'training.json',record)
        print(row,flush=True)
    assert len(history)==EPOCHS and record['best']>=1
    chosen = torch.load(OUT/('candidate-%02d.pt'%record['best']),map_location='cpu',weights_only=True)
    assert chosen['signature']==record['signature'] and chosen['epoch']==record['best']
    save(OUT/'best.pt',chosen)
    net = LaneRefit.load(OUT/'best.pt')
    assert abs(evaluate(net,validation)['val']-best)<1.e-6
    record.update(complete=True,checkpoint=digest(OUT/'best.pt'))
    atomic_json(OUT/'training.json',record)
    atomic_json(WEB/'training.json',record)
    print('selected',record['best'],'samples',nfit*len(history),'sha256',record['checkpoint'])


def reassigned(q,e,y,positive):
    a,b,d = match(q,y)
    half = int((match(q.astype('f8'),y)[2]<=.5).sum())
    close = d<=1.
    a,b = a[close],b[close]
    hits = int((e[np.ix_(a,a)] & positive[np.ix_(b,b)]).sum())
    return np.array([1,len(q),len(y),len(a),half,hits,int(positive.sum())],dtype='i8')


@torch.inference_mode()
def review_block(ids):
    sums = np.zeros((2,7),'i8')
    for i in ids:
        q,x,e = observation(i)
        y,pos = truth(i)
        delta,prob = trained(torch.from_numpy(x))
        mask = x[:,SUPPORT,None]>0
        updated = np.where(mask,np.clip(q+delta.numpy(),LO,HI),q).astype('f4')
        assert np.all(updated[~mask[:,:,0]]==q[~mask[:,:,0]])
        sums[0] += reassigned(q,e,y,pos)
        sums[1] += reassigned(updated,e,y,pos)
    return sums


def summary(array):
    n,p,y,h,a,e,t = map(int,array)
    return dict(frames=n,pred=p,target_lanes=y,tp=h,half=a,true_edges=e,target_edges=t,
                f1=2*h/max(p+y,1),successor_recall=e/max(t,1))


def verify():
    global trained
    bind()
    train = read(OUT/'training.json')
    assert train['complete'] and train['checkpoint']==digest(OUT/'best.pt')
    trained = LaneRefit.load(OUT/'best.pt')
    ids = np.flatnonzero(split==3)
    assert len(ids)==train['counts']['3']['frames']
    routes = data('route')[ids]
    blocks = np.split(ids,np.flatnonzero(np.diff(routes))+1)
    with mp.get_context('fork').Pool(12) as pool:
        by_route = np.array(list(pool.imap(review_block,blocks)))
    base,candidate = by_route.sum(0)
    result = dict(baseline=summary(base),v11=summary(candidate),routes=len(blocks),
                  by_route=by_route.tolist(),checkpoint=train['checkpoint'])
    print(result['baseline'],result['v11'])
    atomic_json(OUT/'held.json',result)


if __name__=='__main__':
    {'features':features,'smoke':smoke,'train':train,'verify':verify}[sys.argv[1]]()
