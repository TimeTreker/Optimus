"""Fit spatial gates to frozen V9 displacements. No direct recovery-window supervision."""
import multiprocessing as mp
import numpy as np
import sys

import torch
from torch.nn import functional as F

from audit_topology_v5 import BLANK
from diagnose_topology_v6 import EMPTY
from diagnose_topology_v7 import V6
from diagnose_topology_v8 import V7
from diagnose_topology_v10 import verify,V9
from point_topology import SUPPORT
from precision_recovery import Refiner,combine,RESIDUAL_M
from gated_recovery import AdjustmentGate,GatedRecovery,taper,parts,ramp
from train_topology_v9 import prepare as v9_prepare
from temporal_topology import SHIFT_M,LO,HI
from topology_v5_data import CKPT,OUT,ROOT,Inputs,MANIFEST,digest,read,atomic_json,arr
from train_fusion5k import save
from train_topology_v6 import BASE
from train_topology_v8 import collect,collate,WINDOWS,SEED

NAMES = ('uniform','point')


def load_stream(cuts,arm='point',folder=OUT,timing='short',mix=1.):
    return GatedRecovery.from_weights(cuts,BASE,V6/'point.pt',V7/'recovery.pt',V9/'precise.pt',
            folder/(arm+'.pt') if arm else None,digest(CKPT),timing=timing,mix=mix)


@torch.no_grad()
def prepare(groups,calibrate=False):
    net = Refiner.load(V9/'precise.pt',V7/'recovery.pt')
    result = []
    for x,edges in v9_prepare(groups):
        delta = net(torch.from_numpy(x[:,:172])).flatten(1).numpy()
        row = np.column_stack([x,delta])
        if calibrate:
            # Supervise the utility of each correction component on training data.
            xt = torch.from_numpy(x)
            valid = (xt[:,SUPPORT]>0).float()
            steady,shape,center,target = xt[:,172:268].reshape(-1,4,12,2).unbind(1)
            d = torch.from_numpy(delta).reshape(-1,12,2)
            shift,local = parts(xt,d)
            def error(update):
                mv = combine(xt,steady,shape,xt[:,268],update)
                return (torch.clamp(center+mv,center.new_tensor(LO),center.new_tensor(HI))-target).norm(dim=2)
            full = error(d)
            benefit = ((error(local)-full)*valid).sum(1)/valid.sum(1).clamp_min(1)
            benefit = torch.cat([benefit[:,None],error(shift)-full],1)
            labels = (benefit/.025).sigmoid()
            row = np.column_stack([row,labels.numpy()])
        result.append((row,edges))
    return result


def objective(net,rows,edges):
    z,x = rows[:,:172],rows[:,:76]
    steady,shape,center,target = rows[:,172:268].reshape(-1,4,12,2).unbind(1)
    valid = x[:,SUPPORT]>0
    delta = net(z,rows[:,269:293].reshape(-1,12,2))
    movement = combine(x,steady,shape,rows[:,268],delta)
    anchor = combine(x,steady,shape,rows[:,268],torch.zeros_like(delta))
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
    # Expose the same pre-correction candidate to both curves. Penalize only
    # declines against the no-additional-motion geometry, including near the cutoffs.
    ref = torch.where(valid[:,:,None],torch.clamp(center+anchor,center.new_tensor(LO),
                      center.new_tensor(HI)),center)
    d0 = (ref-target).norm(dim=-1).mean(-1)
    regress = F.relu(((.5-d0)/.055).sigmoid()-close)+F.relu(((1.-d0)/.07).sigmoid()-hit)
    risk = regress[valid.any(1)].mean()
    total = geom+.28*half+.22*one+.22*pair+.18*risk
    if rows.shape[1]>293:
        logits = net.net(torch.cat([z,rows[:,269:293]/RESIDUAL_M],1))
        labels = rows[:,293:]
        errors = F.binary_cross_entropy_with_logits(logits,labels,reduction='none')
        shift_loss = errors[valid.any(1),0].mean()
        point_loss = errors[:,1:][valid].mean()
        total = total+.12*(shift_loss+point_loss)
    return total,half,pair,one,geom,risk


def fit(groups,folder,arm,epochs):
    torch.manual_seed(SEED)
    net = AdjustmentGate(arm)
    params = sum(p.numel() for p in net.parameters())
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00005)
    trace = []
    for epoch in range(1,epochs+1):
        total = torch.zeros(6)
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
    save(path,dict(gate=net.state_dict(),parent=digest(V9/'precise.pt'),manifest=MANIFEST,
                   kind=arm,epochs=epochs,limit=RESIDUAL_M))
    return dict(checkpoint=digest(path),history=trace,parameters=params)


def train(pilot,calibrate=False):
    verify()
    assert read(OUT/'diagnosis.json')['manifest']==MANIFEST
    root = OUT/'calibration' if calibrate else OUT
    folder = root/'pilot' if pilot else root
    folder.mkdir(exist_ok=True,parents=True)
    n,epochs = (2,3) if pilot else (50,30)
    if not pilot:
        assert read(root/'pilot/pass.json')['frames']==200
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
    summary = dict(manifest=MANIFEST,seed=SEED,parent=digest(V9/'precise.pt'),epochs=epochs,
                   clips=n,frames=n*len(set(i for a,b in WINDOWS for i in range(a,b))),
                   window_frames=n*sum(b-a for a,b in WINDOWS),supervised_frames=len(groups),
                   fit_lanes=int(data[:,SUPPORT].any(1).sum()),edges=len(links),windows=WINDOWS)
    print('training set',summary)
    groups = prepare(groups,calibrate)
    methods = {k:fit(groups,folder,k,epochs) for k in (('point',) if calibrate else NAMES)}
    summary.update(methods=methods,loss=[x[0] for x in methods['point']['history']])
    atomic_json(folder/'training.json',summary)
    return folder


def smoke(calibrate=False):
    from test_topology_v7 import tests
    tests()
    assert taper(0.)==taper(.4)==1. and taper(.6)<1.e-10 and taper(.7)==0.
    assert all(taper(t/100.)>=taper((t+1)/100.) for t in range(80))
    z = torch.zeros((4,172))
    z[1:,SUPPORT] = 1.
    z[2,55:59] = 0.
    raw = torch.full((4,12,2),.1)
    for k in NAMES:
        net = AdjustmentGate(k)
        delta = net(z,raw)
        torch.testing.assert_close(delta,raw*.5*(z[:,SUPPORT]>0)[:,:,None])
        assert net(z,raw*5).norm(dim=-1).max()<=RESIDUAL_M+1.e-6
    print('PASS V10 initialization, supported points, clock and residual caps')
    assert ramp(.1)==.5 and ramp(.4)==1. and ramp(.6)<1.e-10
    folder = train(True,calibrate)
    data = Inputs()
    count = 0
    for c in range(2):
        live = load_stream(data.cuts,folder=folder,timing='safe' if calibrate else 'short')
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
    elif sys.argv[1]=='calibrate':
        smoke(True)
        train(False,True)
    elif sys.argv[1]=='stream':
        stream_test()
    else:
        raise ValueError(sys.argv[1])
