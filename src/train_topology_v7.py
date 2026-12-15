"""Refit post-interruption lane geometry. Existing networks and scores are frozen."""
import argparse
import multiprocessing as mp

import numpy as np
import torch
from torch.nn import functional as F

from diagnose_topology_v7 import check_sources, load_model, V6
from diagnose_topology_v6 import observe
from train_topology_v6 import BASE, examples
from topology_v5_data import OUT, ROOT, CKPT, Inputs, Targets, MANIFEST, arr, read, digest, atomic_json
from temporal_topology import TemporalTopology, NODE
from point_topology import SUPPORT
from recovery_topology import RecoveryGeometry, RecoveryReadout, RecoveryTopology, current_residual
from train_fusion5k import save

# Cold starts approximate a completely expired buffer. Omit both six-frame
# scoring windows from the new head's supervision; the original encoders saw them.
WINDOWS = [(0,8),(8,16),(16,24),(24,32),(32,40),(40,50),
           (56,64),(64,72),(72,80),(86,93),(93,100)]
SEED = 151217


def collect(c):
    src,truth = Inputs(),Targets()
    rows = []
    starts = dict(WINDOWS)
    stop = 0
    for i,step,field,graph in src.clip(c):
        j = i%100
        if j in starts:
            stream = TemporalTopology(src.cuts)
            stop = starts[j]
        if j>=stop:
            continue
        assert j not in range(50,56) and j not in range(80,86)
        p = observe(stream,step,field,graph,False)
        direct = current_residual(p,stream.memory.tracks.state.lanes,graph)
        labels = examples(p,truth(i))
        ok = p.history_weight.any(1) & (labels[:,-25]>0)
        rows.append(np.column_stack([p.x[ok],direct[ok].reshape(-1,24),labels[ok,-24:]]))
    assert len(rows)==88
    return np.concatenate(rows)


def loss_fn(net,batch):
    x = batch[:,:NODE]
    direct = batch[:,NODE:NODE+24].reshape(-1,12,2)
    target = batch[:,-24:].reshape(-1,12,2)
    valid = x[:,SUPPORT]>0
    pred = net(x,direct)
    assert not pred[~valid].count_nonzero()
    err = F.smooth_l1_loss(pred,target,beta=.15,reduction='none').mean(2)
    geom = (err*valid).sum(1)/valid.sum(1)
    # Smooth margins emphasize lanes near the two scoring radii. Unsupported
    # points contribute to lane distance but receive no correction or gradient.
    dist = torch.linalg.vector_norm(pred-target,dim=2).mean(1)
    margins = ((dist-1.)/.09).sigmoid()+.5*((dist-.5)/.09).sigmoid()
    weight = 1.+.25*(x[:,70:72].sum(1)>0)
    return ((geom+.18*margins)*weight).mean()


def load(folder=OUT):
    return RecoveryReadout.load(BASE,V6/'point.pt',folder/'recovery.pt',digest(CKPT))


def train(pilot,epochs):
    n = 2 if pilot else 50
    folder = OUT/'pilot' if pilot else OUT
    folder.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with mp.get_context('fork').Pool(min(n,12)) as pool:
        rows = list(pool.imap(collect,range(n)))
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    data = torch.from_numpy(np.concatenate(rows))
    assert data.isfinite().all()
    net = RecoveryGeometry(load_model().base)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00005)
    history = []
    for epoch in range(1,epochs+1):
        total = 0.
        for idx in torch.randperm(len(data)).split(512):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net,data[idx])
            loss.backward()
            assert torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)>0
            opt.step()
            total += float(loss.detach())*len(idx)
        schedule.step()
        history.append(total/len(data))
        if epoch==1 or epoch%10==0 or epoch==epochs:
            print('epoch',epoch,'fit lanes',len(data),'loss',round(history[-1],6))
    path = folder/'recovery.pt'
    save(path,dict(geometry=net.state_dict(),point=digest(V6/'point.pt'),manifest=MANIFEST,epochs=epochs))
    atomic_json(folder/'training.json',dict(manifest=MANIFEST,windows=WINDOWS,seed=SEED,epochs=epochs,
                fit_lanes=len(data),frames=n*88,clips=n,loss=history,checkpoint=digest(path),
                point=digest(V6/'point.pt'),base=digest(BASE)))
    return load(folder)


def smoke():
    from test_topology_v7 import tests
    tests()
    model = train(True,3)
    src = Inputs()
    count = 0
    for c in range(2):
        stream = RecoveryTopology(src.cuts,model)
        for i,step,field,raw in src.clip(c):
            j = i%100
            p = observe(stream,step,field,raw,7<=j<26 or 52<=j<77)
            if j in (26,77):
                assert stream.reentry.weight==1 and not p.history_weight.any()
            if j in (42,93):
                assert stream.reentry.weight==0
            if stream.reentry.weight>0 and p.history_weight.any():
                count += 1
    assert count
    atomic_json(OUT/'pilot/pass.json',dict(frames=200,active=count))
    print('PASS two pilot streams',count)


@torch.inference_mode()
def stream_test():
    from prepare_fusion5k import base_scene,RIG
    torch.set_num_threads(8)
    torch.backends.mha.set_fastpath_enabled(False)
    scene,cuts = base_scene(CKPT)
    scene.to(memory_format=torch.channels_last).requires_grad_(False).eval()
    scene.encoder.image.cpu_bf16 = True
    model = load()
    stream = RecoveryTopology(cuts,model)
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
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('smoke','train','stream'))
    parser.add_argument('--epochs',type=int,default=60)
    args = parser.parse_args()
    check_sources()
    assert read(OUT/'diagnosis.json')['manifest']==MANIFEST
    if args.stage=='smoke':
        smoke()
    elif args.stage=='train':
        assert read(OUT/'pilot/pass.json')['frames']==200 and args.epochs>0
        train(False,args.epochs)
    else:
        stream_test()
