"""V9 training uses the V8 collection windows and matched pairs, with V7 frozen."""
import multiprocessing as mp
import sys

import torch
from torch.nn import functional as F

from audit_topology_v5 import BLANK
from diagnose_topology_v6 import EMPTY
from diagnose_topology_v7 import V6
from diagnose_topology_v8 import frozen,V7
from diagnose_topology_v9 import verify
from point_topology import SUPPORT
from precision_recovery import (PrecisionRecovery,Refiner,bounded,features,combine,handoff,RESIDUAL_M)
from temporal_topology import SHIFT_M,LO,HI
from topology_v5_data import CKPT,OUT,ROOT,Inputs,MANIFEST,digest,read,atomic_json,arr
from train_fusion5k import save
from train_topology_v6 import BASE
from train_topology_v8 import collect,collate,WINDOWS,SEED

NAMES = ('rigid','precise')


def load_stream(cuts,arm='precise',folder=OUT,timing=True,early=False):
    return PrecisionRecovery.from_weights(cuts,BASE,V6/'point.pt',V7/'recovery.pt',
            folder/(arm+'.pt'),digest(CKPT),timing=timing,early=early)


@torch.no_grad()
def prepare(groups):
    """Cache V7's deployed shape per group. Only x, direct, shape and steady enter features."""
    head = frozen().geometry
    result = []
    for start in range(0,len(groups),64):
        items = groups[start:start+64]
        rows,_ = collate(items)
        x = rows[:,:76]
        direct,old,steady,center,target = rows[:,76:-1].reshape(-1,5,12,2).unbind(1)
        valid = (x[:,SUPPORT]>0)[:,:,None]
        diff = (head(x,direct)-old)*valid
        mean = diff.sum(1,keepdim=True)/valid.sum(1,keepdim=True).clamp_min(1)
        shape = bounded(old+.5*(diff-mean),SHIFT_M)
        z = features(x,direct,shape,steady)
        alpha = handoff(x,shape,steady,rows[:,-1])
        extra = torch.cat([z,steady.flatten(1),shape.flatten(1),center.flatten(1),
                           target.flatten(1),alpha[:,None]],dim=1).numpy()
        offset = 0
        for group,edges in items:
            result.append((extra[offset:offset+len(group)],edges))
            offset += len(group)
    return result


def objective(net,rows,edges):
    z,x = rows[:,:172],rows[:,:76]
    steady,shape,center,target = rows[:,172:-1].reshape(-1,4,12,2).unbind(1)
    valid = x[:,SUPPORT]>0
    delta = net(z)
    movement = combine(x,steady,shape,rows[:,-1],delta)
    curve = torch.where(valid[:,:,None],torch.clamp(center+movement,center.new_tensor(LO),
                        center.new_tensor(HI)),center)
    assert torch.equal(curve[~valid],center[~valid])
    d = (curve-target).norm(dim=-1).mean(-1)
    hit = ((1.-d)/.07).sigmoid()
    close = ((.5-d)/.055).sigmoid()
    err = F.smooth_l1_loss(curve,target,beta=.12,reduction='none').mean(-1)
    local = (err*valid).sum(1)/valid.sum(1).clamp_min(1)
    half = (1.-close)[valid.any(1)].mean()
    one = (1.-hit)[valid.any(1)].mean()
    geom = local[valid.any(1)].mean()
    pair = geom.new_zeros(())
    if len(edges):
        u,v = edges.T
        gap = curve[v,0]-curve[u,-1]
        true_gap = target[v,0]-target[u,-1]
        pair = (1.-hit[u]*hit[v]).mean()+.25*F.smooth_l1_loss(gap,true_gap,beta=.2)
    total = geom+.28*half+.22*one+.22*pair+.35*delta.square().mean()
    return total,half,pair,one,geom


def fit(groups,folder,arm,epochs):
    torch.manual_seed(SEED)
    net = Refiner(arm)
    params = sum(p.numel() for p in net.parameters())
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00005)
    trace = []
    for epoch in range(1,epochs+1):
        total = torch.zeros(5)
        for ids in torch.randperm(len(groups)).split(48):
            rows,edges = collate([groups[j] for j in ids.tolist()])
            opt.zero_grad(set_to_none=True)
            terms = objective(net,rows,edges)
            terms[0].backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            opt.step()
            total += torch.stack(terms).detach()*len(ids)
        trace.append((total/len(groups)).tolist())
        sched.step()
        if epoch in (1,epochs) or epoch%5==0:
            print(arm,epoch,trace[-1])
    path = folder/(arm+'.pt')
    save(path,dict(geometry=net.state_dict(),parent=digest(V7/'recovery.pt'),manifest=MANIFEST,
                   kind=arm,epochs=epochs,limit=RESIDUAL_M))
    return dict(checkpoint=digest(path),history=trace,parameters=params)


def train(pilot):
    verify()
    assert read(OUT/'diagnosis.json')['manifest']==MANIFEST
    folder = OUT/'pilot' if pilot else OUT
    folder.mkdir(exist_ok=True)
    n,epochs = (2,3) if pilot else (50,30)
    if not pilot:
        assert read(OUT/'pilot/pass.json')['frames']==200
    torch.set_num_threads(1)
    groups = []
    with mp.get_context('fork').Pool(min(n,10)) as pool:
        for j,rows in enumerate(pool.imap(collect,range(n)),1):
            groups.extend(rows)
            if j%10==0:
                print('clips',j,len(groups),'frames with support')
    torch.set_num_threads(4)
    data,links = collate(groups)
    assert data.isfinite().all() and len(links)>0
    summary = dict(manifest=MANIFEST,seed=SEED,parent=digest(V7/'recovery.pt'),epochs=epochs,
                   clips=n,frames=n*len(set(i for a,b in WINDOWS for i in range(a,b))),
                   window_frames=n*sum(b-a for a,b in WINDOWS),supervised_frames=len(groups),
                   fit_lanes=int(data[:,SUPPORT].any(1).sum()),edges=len(links),windows=WINDOWS)
    print('training set',summary)
    groups = prepare(groups)
    methods = {k:fit(groups,folder,k,epochs) for k in NAMES}
    summary.update(methods=methods,loss=[x[0] for x in methods['precise']['history']])
    atomic_json(folder/'training.json',summary)
    return folder


def smoke():
    from test_topology_v7 import tests
    tests()
    x = torch.zeros((4,76))
    x[:,SUPPORT] = torch.tensor([0.,.35,.8,1.])[:,None]
    curve = torch.zeros((4,12,2))
    for w in torch.linspace(0,1,17):
        alpha = handoff(x,curve,curve,w)
        assert (alpha.diff()<=0).all() and alpha.min()>=0 and alpha.max()<=1
        if w in (0.,1.):
            assert torch.all(alpha==w)
    for k in NAMES:
        z = features(x,curve,curve,curve)
        net = Refiner(k)
        assert not net(z).any()
        with torch.no_grad():
            net.net[-1].bias.fill_(3.)
        assert net(z).norm(dim=-1).max()<=RESIDUAL_M+1.e-6
    print('PASS V9 initialization, handoff bounds and residual caps')
    folder = train(True)
    data = Inputs()
    count = 0
    for c in range(2):
        live = load_stream(data.cuts,folder=folder)
        for i,step,field,raw in data.clip(c):
            j = i%100
            if 10<=j<29 or 55<=j<76:
                field,raw = BLANK,EMPTY
            g = live.step(step,field,raw)
            if j in (29,76):
                assert live.reentry.weight==1 and not live.memory.topology['lanes'][0]['age']
            if j in (45,92):
                assert live.reentry.weight==0
            if live.reentry.weight:
                count += 1
            for l in g['lanes']:
                if 'supported' in l:
                    assert not any(m and not ok for m,ok in zip(l['moved'],l['supported']))
    assert count
    print('PASS 200 pilot frames, reappearance, fade and unsupported points')
    atomic_json(folder/'pass.json',dict(frames=200,recovery=count))


@torch.inference_mode()
def stream_test():
    from prepare_fusion5k import base_scene,RIG
    torch.set_num_threads(8)
    torch.backends.mha.set_fastpath_enabled(False)
    scene,cuts = base_scene(CKPT)
    scene.to(memory_format=torch.channels_last).requires_grad_(False).eval()
    scene.encoder.image.cpu_bf16 = True
    stream = load_stream(cuts)
    data = Inputs()
    rows = read(ROOT/'samples.json')
    rgb,lidar,motion,returns = map(arr,('rgb','lidar','motion','returns'))
    log = []
    for i in [*range(12),*range(1600,1612)]:
        ids = [[rows[i]['previous'],i]]
        with torch.autocast('cpu',dtype=torch.bfloat16):
            out = stream.sensor_step(scene,data.steps[i],torch.from_numpy(rgb[ids]),
                    torch.from_numpy(lidar[ids]),torch.from_numpy(motion[[i]]),
                    torch.from_numpy(returns[[i]]).float(),calibration=scene.encoder.camera_parameters(RIG))
        assert out['virtual_divider'].shape==(1,64,64) and out['virtual_divider'].isfinite().all()
        g = out['corrected_graph']
        moved = sum('shift_m' in v for v in g['lanes'])
        if i%100==0:
            assert moved==0
        log.append([i,len(out['observation_graph']['lanes']),len(g['lanes']),len(g['successors']),moved])
    assert any(l[-1] for l in log)
    print('raw RGB + LiDAR PASS',log)
    atomic_json(OUT/'stream.json',dict(virtual_divider=True,frames=log))


if __name__=='__main__':
    if sys.argv[1]=='smoke':
        smoke()
    elif sys.argv[1]=='train':
        train(False)
    elif sys.argv[1]=='stream':
        stream_test()
    else:
        raise ValueError(sys.argv[1])
