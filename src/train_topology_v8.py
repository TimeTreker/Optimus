"""Continue V7 with deployed geometry, including paired supervision of directed endpoints."""
import copy
import multiprocessing as mp
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

from audit_topology_v5 import BLANK
from connected_recovery import ConnectedRecovery
from diagnose_topology_v6 import observe,EMPTY
from diagnose_topology_v7 import V6
from diagnose_topology_v8 import V7, frozen, verify
from point_topology import render,SUPPORT
from recovery_topology import current_residual,Reacquisition
from temporal_topology import TemporalTopology,SHIFT_M,LO,HI
from topology_v5_data import CKPT,OUT,ROOT,Inputs,Targets,MANIFEST,digest,read,atomic_json,arr
from train_fusion5k import save
from train_topology_v6 import BASE

# No direct supervision of either 16-frame measurement window. Different starts
# in an uninterrupted segment yield different histories, never new sensor frames.
WINDOWS = [(0,16),(8,24),(16,32),(24,40),(32,48),(40,50),(66,80),(72,80),(96,100)]
SEED = 151218
NAMES = ('continued','paired')


def load_stream(cuts,arm='paired',folder=OUT,adaptive=False):
    return ConnectedRecovery.from_weights(cuts,BASE,V6/'point.pt',V7/'recovery.pt',
            folder/(arm+'.pt'),digest(CKPT),adaptive=adaptive)


def sample(p,pred,direct,w,y):
    # Readout decisions are independent of geometry and supervision. Associate only
    # surviving candidates, before applying the neural geometry residual.
    g = render(p,pred)
    index = {v['id']:i for i,v in enumerate(p.graph['lanes'])}
    ids = [v['id'] for v in g['lanes']]
    keep = np.array([index[k] for k in ids],dtype=int)
    if not len(ids):
        return
    q = np.asarray([p.graph['lanes'][i]['center'] for i in keep])
    ref = y['center'].numpy()
    d = np.linalg.norm(q[:,None]-ref[None],axis=-1).mean(-1)
    a,b = linear_sum_assignment(d)
    valid = d[a,b]<=1.35
    a,b = a[valid],b[valid]
    active = p.history_weight[keep[a]].any(1)
    if not active.any():
        return
    nodes = {ids[j]:i for i,j in enumerate(a)}
    links = []
    known = (y['edges'].bool() & y['known']).numpy()
    for e in g['successors']:
        u,v = nodes.get(e['from']),nodes.get(e['to'])
        if u is not None and v is not None and (active[u] or active[v]) and known[b[u],b[v]]:
            links.append((u,v))
    idx = keep[a]
    rows = np.column_stack([p.x[idx],direct[idx].reshape(-1,24),
                            pred.old_delta[idx].reshape(-1,24),pred.point_delta[idx].reshape(-1,24),
                            q[a].reshape(-1,24),ref[b].reshape(-1,24),np.full(len(a),w)])
    return rows.astype('f4'),np.asarray(links,dtype='i8').reshape(-1,2)


def collect(c):
    data,truth,model = Inputs(),Targets(),frozen()
    clip = list(data.clip(c))
    groups = []
    for start,end in WINDOWS:
        stream = TemporalTopology(data.cuts)
        # Empty state simulates a fully expired buffer, followed by actual measurements.
        gate = Reacquisition()
        gate.last = 0.
        for i,step,field,raw in clip[start:end]:
            assert i%100 not in range(50,66) and i%100 not in range(80,96)
            p = observe(stream,step,field,raw,False)
            w = gate.update(2.+stream.memory.survey.clock,p,stream.memory.surface_observed)
            if not w or not p.history_weight.any():
                continue
            direct = current_residual(p,stream.memory.tracks.state.lanes,raw)
            s = sample(p,model.point.predict(p),direct,w,truth(i))
            if s is not None:
                groups.append(s)
    return groups


def collate(groups):
    counts = [len(x) for x,_ in groups]
    start = np.cumsum([0]+counts[:-1])
    x = np.concatenate([x for x,_ in groups])
    edges = np.concatenate([e+k for k,(_,e) in zip(start,groups,strict=True)])
    return torch.from_numpy(x),torch.from_numpy(edges)


def objective(net,rows,edges,weight):
    x = rows[:,:76]
    direct,old,steady,center,target = rows[:,76:-1].reshape(-1,5,12,2).unbind(1)
    w = rows[:,-1,None,None]
    valid = x[:,SUPPORT]>0
    estimate = net(x,direct)
    diff = (estimate-old)*valid[:,:,None]
    mean = diff.sum(1,keepdim=True)/valid.sum(1)[:,None,None].clamp_min(1)
    shape = old+.5*(diff-mean)
    shape = shape*(SHIFT_M/shape.norm(dim=-1,keepdim=True).clamp_min(SHIFT_M))
    proposed = center+steady+w*(shape-steady)
    curve = torch.where(valid[:,:,None],torch.clamp(proposed,center.new_tensor(LO),center.new_tensor(HI)),center)
    assert torch.equal(curve[~valid],center[~valid])
    err = F.smooth_l1_loss(curve,target,beta=.15,reduction='none').mean(-1)
    distance = (curve-target).norm(dim=-1).mean(-1)
    hit = ((1.-distance)/.09).sigmoid()
    close = ((.5-distance)/.09).sigmoid()
    local = (err*valid).sum(1)/valid.sum(1).clamp_min(1)
    geometry = ((local+.18*(1.-hit+.5*(1.-close)))*(1.+.25*(x[:,70:72].sum(1)>0)))[valid.any(1)].mean()
    pair = geometry.new_zeros(())
    if len(edges):
        u,v = edges.T
        # A correct directed edge needs both lane matches. Preserve the observed
        # physical gap from the matched target instead of pulling endpoints together.
        gap = curve[v,0]-curve[u,-1]
        true_gap = target[v,0]-target[u,-1]
        align = F.smooth_l1_loss(gap,true_gap,beta=.20,reduction='none').mean(1)
        pair = ((1.-hit[u]*hit[v])+.4*align).mean()
    return geometry+weight*pair,geometry,pair


def fit(groups,folder,arm,epochs):
    net = copy.deepcopy(frozen().geometry).train().requires_grad_(True)
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(net.parameters(),lr=.00015,weight_decay=.0002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00001)
    weight = .16 if arm=='paired' else 0.
    trace = []
    for epoch in range(1,epochs+1):
        total = torch.zeros(3)
        for ids in torch.randperm(len(groups)).split(48):
            rows,edges = collate([groups[j] for j in ids.tolist()])
            opt.zero_grad(set_to_none=True)
            terms = objective(net,rows,edges,weight)
            terms[0].backward()
            assert torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)>0
            opt.step()
            total += torch.stack(terms).detach()*len(ids)
        trace.append((total/len(groups)).tolist())
        sched.step()
        if epoch in (1,epochs) or epoch%10==0:
            print(arm,epoch,trace[-1])
    path = folder/(arm+'.pt')
    save(path,dict(geometry=net.state_dict(),parent=digest(V7/'recovery.pt'),manifest=MANIFEST,epochs=epochs))
    return dict(checkpoint=digest(path),history=trace,pair_weight=weight)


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
    methods = {k:fit(groups,folder,k,epochs) for k in NAMES}
    summary.update(methods=methods,loss=[x[0] for x in methods['paired']['history']])
    atomic_json(folder/'training.json',summary)
    return folder


def smoke():
    from test_topology_v7 import tests
    tests()
    folder = train(True)
    data = Inputs()
    count = 0
    for c in range(2):
        live = load_stream(data.cuts,folder=folder,adaptive=True)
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
    stream = load_stream(cuts,adaptive=True)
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
