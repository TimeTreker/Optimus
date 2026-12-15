"""Fit the optional readout. The frozen sensor graphs are never re-labelled as observations."""
import argparse
import multiprocessing as mp
import time
from collections import Counter
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from topology_v5_data import (OUT, ROOT, Inputs, Targets, CKPT, check, read, digest,
                              atomic_json, provenance, arr)
from temporal_topology import TemporalTopology, TopologyHead, edge_inputs, correct
from train_fusion5k import save


def supervised(p,y):
    # Offline association only, after all inputs have been fixed.
    q = np.asarray([v['center'] for v in p.graph['lanes']]).reshape(-1,12,2)
    truth = y['center'].numpy()
    d = np.linalg.norm(q[:,None]-truth[None],axis=-1).mean(-1)
    a,b = linear_sum_assignment(d)
    close = d[a,b] <= 1.
    pairs = np.full(len(q),-1,dtype=int)
    pairs[a[close]] = b[close]
    delta = np.zeros_like(q)
    near = d[a,b] <= 1.35
    delta[a[near]] = truth[b[near]]-q[a[near]]
    usable = np.zeros(len(q))
    usable[a[near]] = 1
    target = np.full(len(p.pair),-1.)
    u,v = pairs[p.pair].T
    matched = np.flatnonzero((u>=0)&(v>=0))
    known = matched[y['known'].numpy()[u[matched],v[matched]].astype(bool)]
    target[known] = y['edges'].numpy()[u[known],v[known]]
    active = p.history_weight.any(1)
    nodes = np.column_stack((p.x,(pairs>=0),usable,delta.reshape(len(q),24)))[active]
    links = np.column_stack((edge_inputs(p),target,p.vote_weight,p.vote_ratio))
    return nodes.astype('f4'),links.astype('f4')


def collect(c):
    data,truth = Inputs(),Targets()
    stream = TemporalTopology(data.cuts)
    nodes,edges = [],[]
    rows = Counter()
    for i,step,field,graph in data.clip(c):
        p = stream.observe(step,field,graph)
        if i%100 == 0:
            assert not p.history_weight.any() and not p.vote_weight.any()
        x,e = supervised(p,truth(i))
        rows.update(frames=1, proposals=len(p.x), active=len(x), edges=len(e),
                    known=int((e[:,-3]>=0).sum()), consensus=int((e[:,-2]>0).sum()),
                    missing=int((p.edge[:,0]==0).sum()), occluded=int((p.x[:,-4]>0).sum()))
        nodes.append(x)
        edges.append(e)
    return np.concatenate(nodes),np.concatenate(edges),rows


def materialize(clips,folder):
    counts = Counter()
    start = time.monotonic()
    with mp.get_context('fork').Pool(min(12,len(clips))) as pool:
        for c,(x,e,stats) in zip(clips,pool.imap(collect,clips),strict=True):
            assert stats['frames']==100 and np.isfinite(x).all() and np.isfinite(e).all()
            np.savez(folder/f'clip-{c:02d}.npz',nodes=x,edges=e)
            counts.update(stats)
            if counts['frames']%1000==0:
                print('frames',counts['frames'],round(time.monotonic()-start,1),'s')
    print(dict(counts))
    atomic_json(folder/'build.json',dict(counts=counts,clips=list(clips),
                hashes=[digest(folder/f'clip-{c:02d}.npz') for c in clips]))


def mean(value,weight):
    return (value*weight).sum()/weight.sum().clamp_min(1.)


def losses(model,nodes,edges,temporal):
    x = nodes[:,:-26]
    label,valid = nodes[:,-26],nodes[:,-25]
    target = nodes[:,-24:].reshape(-1,12,2)
    score,shift,link = model(x,edges[:,:-3])
    presence = F.binary_cross_entropy_with_logits(score,label)
    geometry = mean(F.smooth_l1_loss(shift,target,beta=.18,reduction='none').mean((1,2)),valid)
    # Use the frozen raw keyframes as a stop-gradient teacher in overlapping regions.
    historical = x[:,24:48].reshape(-1,12,2)
    support = x[:,48:60]
    aligned = mean(F.smooth_l1_loss(shift,historical,beta=.15,reduction='none').mean(2),support)
    y,weight,vote = edges[:,-3:].T
    known = F.binary_cross_entropy_with_logits(link,y.clamp_min(0),reduction='none')
    topology = .5*(mean(known,(y==1).float()) + mean(known,(y==0).float()))
    # No negative label for an unobserved pair. Agreement is measured only with
    # both endpoints simultaneously visible in at least two prior keyframes.
    consistency = mean((link.sigmoid()-vote).square(),weight)
    total = presence+4*geometry+topology+temporal*(.8*aligned+.35*consistency)
    return torch.stack([total,presence,geometry,topology,aligned,consistency])


def train(folder,epochs,temporal,name):
    data = read(folder/'build.json')
    nodes,edges = [],[]
    for c,key in zip(data['clips'],data['hashes'],strict=True):
        path = folder/f'clip-{c:02d}.npz'
        assert digest(path)==key
        with np.load(path) as r:
            nodes.append(torch.from_numpy(r['nodes']))
            edges.append(torch.from_numpy(r['edges']))
    nodes,edges = torch.cat(nodes),torch.cat(edges)
    assert (edges[:,-2]>0).any() and (edges[:,-3]==1).any()
    torch.manual_seed(151215)
    model = TopologyHead()
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0002)
    history = []
    start = time.monotonic()
    batches = max(1,(max(len(nodes),len(edges))+1023)//1024)
    for epoch in range(1,epochs+1):
        running = torch.zeros(6)
        idx,jdx = [torch.randperm(len(v)).tensor_split(batches) for v in (nodes,edges)]
        for k,(a,b) in enumerate(zip(idx,jdx,strict=True)):
            opt.zero_grad(set_to_none=True)
            values = losses(model,nodes[a],edges[b],temporal)
            values[0].backward()
            if k==0:
                grad = [float(layer[-1].weight.grad.norm()) for layer in (model.lane,model.link)]
                assert min(grad)>0
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
            opt.step()
            running += values.detach()
        schedule.step()
        keys = ['loss','presence','geometry','topology','alignment','vote']
        record = dict(zip(keys,(running/batches).tolist()),epoch=epoch,grad=grad)
        history.append(record)
        if epoch==1 or epoch==epochs or epoch%10==0:
            print(name,epoch,[round(v,5) for v in (running/batches).tolist()],round(time.monotonic()-start,2))
    path = folder/(name+'.pt')
    save(path,dict(model=model.state_dict(),checkpoint=digest(CKPT),temporal=temporal,
                   build=digest(folder/'build.json'),epochs=epochs))
    atomic_json(folder/(name+'.json'),dict(history=history,seed=151215,temporal=temporal,
                parameters=sum(p.numel() for p in model.parameters()),checkpoint=digest(path)))
    return TopologyHead.load(path,digest(CKPT))


def smoke():
    from test_topology_v5 import tests
    tests()
    folder = OUT/'pilot'
    folder.mkdir(exist_ok=True)
    materialize([0,1],folder)
    torch.set_num_threads(3)
    model = train(folder,3,1.,'pilot')
    data = Inputs()
    stream = TemporalTopology(data.cuts,model)
    hits = 0
    for i,step,field,raw in data.clip(0):
        graph = stream.step(step,field,raw)
        if i==0:
            assert graph['lanes']==stream.memory.topology['lanes']
        hits += sum(l.get('shift_m',0)>0 for l in graph['lanes'])
    assert hits>0
    print('pilot PASS',hits,'corrected lanes')
    atomic_json(folder/'pass.json',dict(frames=200,corrected=hits))


@torch.inference_mode()
def stream_test():
    from prepare_fusion5k import base_scene,RIG
    torch.set_num_threads(8)
    torch.backends.mha.set_fastpath_enabled(False)
    scene,cuts = base_scene(CKPT)
    scene.to(memory_format=torch.channels_last).requires_grad_(False).eval()
    scene.encoder.image.cpu_bf16 = True
    model = TopologyHead.load(OUT/'temporal.pt',digest(CKPT))
    stream = TemporalTopology(cuts,model)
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
    parser.add_argument('stage',choices=['check','smoke','build','train','stream'])
    parser.add_argument('--epochs',type=int,default=32)
    parser.add_argument('--temporal',choices=['on','off','both'],default='both')
    args = parser.parse_args()
    if args.stage=='check':
        check()
    else:
        assert read(OUT/'check.json')['inputs']==provenance()
        if args.stage=='smoke':
            smoke()
        elif args.stage=='build':
            assert read(OUT/'pilot/pass.json')['frames']==200
            materialize(range(50),OUT)
        elif args.stage=='train':
            assert read(OUT/'build.json')['clips']==list(range(50)) and args.epochs>0
            torch.set_num_threads(4)
            for name,flag in [('supervised','off'),('temporal','on')]:
                if args.temporal in ('both',flag):
                    train(OUT,args.epochs,float(flag=='on'),name)
        else:
            stream_test()
