"""Train a historical matching calibration and pointwise geometry on the same 50 clips."""
import argparse
import copy
import multiprocessing as mp
import time

import numpy as np
from scipy.optimize import minimize, linear_sum_assignment
from scipy.special import expit
import torch
from torch.nn import functional as F

from topology_v5_data import OUT,ROOT,CKPT,Inputs,Targets,MANIFEST,arr,read,digest,atomic_json
from diagnose_topology_v6 import V5,observe,verify
from temporal_topology import TemporalTopology,TopologyHead
from point_topology import (PointGeometry,Calibration,PointReadout,PointTopology,AGE,BLOCKED,
                            SUPPORT,calibration_inputs)
from train_fusion5k import save

BASE = V5/'supervised.pt'
# Alternate missing-observation windows, distinct from the two evaluation starts.
AUGMENT = (12,45,82)


def examples(p,y):
    q = np.asarray([l['center'] for l in p.graph['lanes']]).reshape(-1,12,2)
    ref = y['center'].numpy()
    d = np.linalg.norm(q[:,None]-ref[None],axis=-1).mean(-1)
    a,b = linear_sum_assignment(d)
    shift = np.zeros_like(q)
    valid = np.zeros(len(q))
    near = d[a,b]<=1.35
    shift[a[near]] = ref[b[near]]-q[a[near]]
    valid[a[near]] = 1
    # Match-score calibration uses the pre-correction V4 assignment, including
    # inactive tracks, at the same precision and radius as LaneGraphMetrics.
    truth = np.zeros(len(q))
    cost = np.linalg.norm(q.astype('f4')[:,None]-ref[None],axis=-1).mean(-1)
    i,j = linear_sum_assignment(cost)
    truth[i[cost[i,j]<=1.]] = 1
    return np.column_stack([p.x,truth,valid,shift.reshape(len(q),24)]).astype('f4')


def collect(c):
    src,truth = Inputs(),Targets()
    auto,clear = TemporalTopology(src.cuts),TemporalTopology(src.cuts)
    rows = []
    for i,step,field,graph in src.clip(c):
        j = i%100
        p = observe(auto,step,field,graph)
        if j in AUGMENT:
            branch,start = copy.deepcopy(clear),j
        observe(clear,step,field,graph,False)
        masked = None
        if j>=AUGMENT[0] and j-start<15:
            masked = observe(branch,step,field,graph,True)
            assert all(l['age']>=(j-start+1)*.1-1.e-5 for l in masked.graph['lanes'])
        y = truth(i)
        rows.append(examples(p,y))
        if masked is not None:
            rows.append(examples(masked,y))
    assert len(rows)==145
    return np.concatenate(rows)


def fit(features,labels):
    center = features.mean(0)
    scale = features.std(0).clip(.01)
    x = np.column_stack([((features-center)/scale).clip(-6,6),np.ones(len(features))])
    def objective(w):
        z = x@w
        loss = np.logaddexp(0,z).sum()-labels@z+2.*(w[:-1]@w[:-1])
        grad = x.T@(expit(z)-labels)
        grad[:-1] += 4.*w[:-1]
        return loss,grad
    result = minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',
                      options={'maxiter':500,'ftol':1.e-10})
    if not result.success:
        raise RuntimeError(result.message)
    return Calibration(center,scale,result.x)


def reliability(score,label):
    if not len(label):
        return dict(n=0)
    b = np.minimum(9,(10*score).astype(int))
    n = np.bincount(b,minlength=10)
    prob = np.bincount(b,weights=score,minlength=10)
    positive = np.bincount(b,weights=label,minlength=10)
    return dict(n=len(label),brier=float(np.mean((score-label)**2)),
                ece=float(np.abs(prob-positive).sum()/len(label)),rate=float(label.mean()),
                mean=float(score.mean()),bins=n.tolist(),positive=positive.tolist(),sum_score=prob.tolist())


@torch.inference_mode()
def calibrate(base,rows,group):
    old = rows[:,AGE]>0
    x = rows[old,:-26].copy()
    y = rows[old,-26].astype(float)
    logits = base.lane(torch.from_numpy(x))[:,0].numpy()
    features = calibration_inputs(x,logits)
    # Split by entire clip for a separate check of the calibrator alone.
    folds = group[old]%min(5,len(np.unique(group)))
    oof = np.empty(len(y))
    for f in np.unique(folds):
        mask = folds==f
        model = fit(features[~mask],y[~mask])
        oof[mask] = model.predict(features[mask])
    report = {}
    for name,mask in [('all',np.ones(len(y),dtype=bool)),('hidden',x[:,BLOCKED]==1),('visible',x[:,BLOCKED]<1)]:
        report[name] = dict(raw=reliability(expit(logits[mask]),y[mask]),held_clip=reliability(oof[mask],y[mask]))
    return fit(features,y),report


def train(pilot,epochs):
    clips = range(2 if pilot else 50)
    folder = OUT/'pilot' if pilot else OUT
    folder.mkdir(exist_ok=True)
    start = time.monotonic()
    chunks = []
    with mp.get_context('fork').Pool(min(12,len(clips))) as pool:
        for c,chunk in enumerate(pool.imap(collect,clips)):
            assert np.isfinite(chunk).all()
            chunks.append(chunk)
            if c%10==9:
                print(c+1,'clips',round(time.monotonic()-start,1))
    rows = np.concatenate(chunks)
    group = np.repeat(list(clips),[len(v) for v in chunks])
    torch.set_num_threads(4)
    torch.manual_seed(151216)
    base = TopologyHead.load(BASE,digest(CKPT))
    calibration,report = calibrate(base,rows,group)
    for key,r in report.items():
        print(key,r['raw']['n'],'Brier raw / held clip',r['raw']['brier'],r['held_clip']['brier'])
    active = rows[:,SUPPORT].any(1)
    usable = active & (rows[:,-25]>0)
    data = torch.from_numpy(rows[usable])
    net = PointGeometry(base)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00005)
    history = []
    for epoch in range(1,epochs+1):
        total = 0.
        for idx in torch.randperm(len(data)).split(768):
            batch = data[idx]
            x = batch[:,:-26]
            target = batch[:,-24:].view(-1,12,2)
            opt.zero_grad(set_to_none=True)
            prediction = net(x)
            valid = x[:,SUPPORT]>0
            assert not prediction[~valid].count_nonzero()
            err = F.smooth_l1_loss(prediction,target,beta=.15,reduction='none').mean(2)
            loss = ((err*valid).sum(1)/valid.sum(1)).mean()
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            assert grad>0
            opt.step()
            total += float(loss.detach())*len(idx)
        schedule.step()
        history.append(total/len(data))
        if epoch%10==0 or epoch in (1,epochs):
            print('epoch',epoch,round(history[-1],6),round(time.monotonic()-start,1),'s')
    file = folder/'point.pt'
    save(file,dict(scene=digest(CKPT),base=digest(BASE),manifest=MANIFEST,
                   geometry=net.state_dict(),calibration=calibration.state(),epochs=epochs))
    summary = dict(frames=len(clips)*100,augmented=len(clips)*45,starts=list(AUGMENT),
                   proposals=len(rows),active=int(active.sum()),fit_lanes=int(usable.sum()),
                   masked_old=int(((rows[:,AGE]>=.66)&(rows[:,BLOCKED]==1)).sum()),
                   seed=151216,epochs=epochs,calibration=report,loss=history,
                   checkpoint=digest(file),base=digest(BASE))
    atomic_json(folder/'training.json',summary)
    return PointReadout.load(BASE,file,digest(CKPT))


def smoke():
    from test_topology_v6 import tests
    tests()
    model = train(True,3)
    src = Inputs()
    stream = PointTopology(src.cuts,model)
    counts = [0,0]
    for i,step,field,raw in src.clip(0):
        result = stream.step(step,field,raw)
        for l in result['lanes']:
            counts[0] += int(l.get('shift_m',0)>0)
            counts[1] += int(l.get('calibrated',False))
            if 'moved' in l:
                assert not any(m and not u for m,u in zip(l['moved'],l['supported']))
    assert min(counts)>0
    atomic_json(OUT/'pilot/pass.json',dict(frames=200,moved=counts[0],calibrated=counts[1]))
    print('PASS pilot',counts)


@torch.inference_mode()
def stream_test():
    from prepare_fusion5k import base_scene,RIG
    torch.set_num_threads(8)
    torch.backends.mha.set_fastpath_enabled(False)
    scene,cuts = base_scene(CKPT)
    scene.to(memory_format=torch.channels_last).requires_grad_(False).eval()
    scene.encoder.image.cpu_bf16 = True
    model = PointReadout.load(BASE,OUT/'point.pt',digest(CKPT))
    stream = PointTopology(cuts,model)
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
    parser.add_argument('--epochs',type=int,default=50)
    args = parser.parse_args()
    verify()
    assert read(OUT/'diagnosis.json')['manifest']==MANIFEST
    if args.stage=='smoke':
        smoke()
    elif args.stage=='train':
        assert read(OUT/'pilot/pass.json')['frames']==200 and args.epochs>0
        train(False,args.epochs)
    else:
        stream_test()
