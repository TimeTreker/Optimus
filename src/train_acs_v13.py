"""Controlled, matched-budget V1.2/V1.3 readout comparison on whole Town15 clips."""
import argparse
import csv
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from acs_native_stream import RIG, TTL, relative
from acs_native_data import read, digest
from acs_v12 import ResidualPlan, Options, read_goal, reference
from acs_v12_labels import Stream
from acs_v13 import SpatialPlan
from cache_acs_v13 import OUT, GRID, entries, atomic, grid, fingerprint
from town15_scene_targets import outside_vehicle

BATCH = 48
EPOCHS = 8
SEEDS = (1701, 1702, 1703)
FEATURES = ('value', 'ages', 'context', 'ego', 'goal')
MODELS = ('single_cv','single_turn','six_turn')


def laser_field(points, pose):
    # 4 m cells, each with 8 x 8 half-metre subcells for height and intensity.
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    u, v = points[:, 0], -points[:, 1]
    i = ((x + c*u - s*v + 20)*2).astype('f4')
    j = ((y + s*u + c*v + 20)*2).astype('f4')
    keep = (i>=0) & (i<160) & (j>=0) & (j<80)
    a, b = i[keep].astype(int), j[keep].astype(int)
    k = (a//8*10 + b//8)*64 + (a%8)*8 + b%8
    z = np.zeros((200*64,2),'f4')
    np.maximum.at(z[:,0],k,((points[keep,2]+1)/4).clip(.01,1.))
    np.maximum.at(z[:,1],k,points[keep,3].clip(0,1))
    return z.reshape(200,128)


def laser_clip(e):
    torch.set_num_threads(1)
    dest = OUT / 'laser' / (e['tag']+'.npz')
    if dest.exists():
        return e['n']
    c = Stream(e,0,supervise=False,hold=-1,drop=False)
    v = np.zeros((e['n'],200,128),'f2')
    a = np.zeros((e['n'],200,10),'f2')
    a[:,:,:5] = 1.
    latest = None
    cloud = None
    for j, f in enumerate(c.steps):
        if f.reset:
            latest = cloud = None
        for w in f.writes:
            assert w.published <= f.deadline
            for event in w.items:
                if event.source==4 and (latest is None or event.cap>latest.cap):
                    latest = event
                    raw = np.load(Path(e['folder'])/c.files[event.index]['lidar'],allow_pickle=False)
                    cloud = outside_vehicle(raw).copy()
                    cloud[:,:3] += np.array(RIG['lidar']['mount']['xyz_m'],'f4')
        if latest is None or f.deadline-latest.cap>TTL[4]:
            continue
        assert latest.cap<=f.deadline
        v[j] = laser_field(cloud,relative(f.pose,latest.pose))
        live = v[j].any(1)
        a[j,live,4] = (f.deadline-latest.cap)/TTL[4]
        a[j,live,9] = 1
    ego = torch.tensor([(*f.ego,*f.motion) for f in c.steps],dtype=torch.float32)
    goal = read_goal(torch.tensor([f.goal for f in c.steps]),ego)
    with dest.with_suffix('.partial').open('wb') as f:
        np.savez(f,value=v,ages=a,context=np.zeros((e['n'],200,7),'f2'),ego=ego.numpy(),
                 goal=goal.numpy(),active=(a[:,:,9].sum(1)>=3), y=c.labels,valid=c.valid,
                 frame=np.asarray([s.frame for s in c.steps]),sha=e['sha'],
                 trainable=np.asarray([all(k not in c.resets for k in range(j-4,j+1))
                                       for j in range(e['n'])]))
    dest.with_suffix('.partial').replace(dest)
    return e['n']


def load_data(source):
    es = entries()
    if source=='lidar':
        folder = OUT/'laser'
        folder.mkdir(exist_ok=True)
        with mp.get_context('fork').Pool(3) as pool:
            assert sum(pool.map(laser_clip,es))==7073
    else:
        folder = OUT
        assert read(OUT/'cache.json')==fingerprint()
        assert len(read(OUT/'ready.json'))==28
    groups = []
    for idx, e in enumerate(es):
        with np.load(folder/(e['tag']+'.npz'),allow_pickle=False) as z:
            assert str(z['sha'])==e['sha'] and len(z['frame'])==e['n']
            row = {k:torch.from_numpy(z[k]) for k in z.files if k!='sha'}
        row['cid'] = torch.full((e['n'],),idx,dtype=torch.long)
        row['expert'] = torch.full((e['n'],),e['name']=='expert',dtype=torch.bool)
        groups.append(row)
    d = {k:torch.cat([r[k] for r in groups]) for k in groups[0]}
    assert d['valid'].shape==(7073,6) and d['ego'].shape==(7073,6)
    assert all(torch.isfinite(d[k]).all() for k in FEATURES)
    return es,d


def predict(model, d, ix, options):
    x, a, env, car, g = [d[k][ix].float() for k in FEATURES]
    return model(x, a, grid(), car, g, env, options)


def fit(arm,seed,d,source,dest):
    torch.manual_seed(seed)
    opt = Options(turn=arm!='single_cv',environment=source=='native')
    model = SpatialPlan() if arm=='six_turn' else ResidualPlan()
    # Keep the independent diagnostic branch out of the gradient budget.
    model.vehicle.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=0.0005,weight_decay=.01)
    generator = torch.Generator().manual_seed(seed)
    ids = torch.where(d['expert']&d['active']&d['trainable']&d['valid'].any(1))[0]
    assert len(ids)>0 and (d['cid'][ids]<5).all()
    count = int(d['valid'][ids].sum())
    history = []
    for epoch in range(EPOCHS):
        order = ids[torch.randperm(len(ids),generator=generator)]
        total = 0.
        for ix in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            y,_ = predict(model,d,ix,opt)
            use = d['valid'][ix]
            err = F.huber_loss(y,d['y'][ix],reduction='none').mean(-1)
            loss = err[use].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())*int(use.sum())
        history.append(total/count)
        atomic(dest/'progress.json',dict(arm=arm,seed=seed,epoch=epoch+1,loss=history[-1]))
    model.eval()
    with torch.inference_mode():
        all_ids = torch.arange(len(d['ego']))
        pred = torch.cat([predict(model,d,ix,opt)[0] for ix in all_ids.split(BATCH)])
        assert torch.isfinite(pred).all()
    torch.save(dict(arm=arm,seed=seed,source=source,grid=GRID,model=model.state_dict(),
                    epochs=EPOCHS,loss=history),dest/f'{arm}-{seed}.pt')
    return pred,dict(loss=history,train_frames=len(ids),targets=count,
                     params=sum(p.numel() for p in model.parameters() if p.requires_grad))


def score(pred,d,valid):
    if not valid.any():
        return None
    diff = (pred[valid]-d['y'][valid]).double()
    distance = diff.norm(dim=-1)
    lat = diff[:,-1,1]
    j = d['cid'][valid]
    per = torch.stack([lat[j==k].mean() for k in j.unique()])
    return dict(n=int(valid.sum()),clips=len(per),right_clips=int((per<0).sum()),
                signed_y=float(lat.mean()),abs_y=float(lat.abs().mean()),
                right_frames=int((lat<0).sum()),clip_abs_bias=float(per.abs().mean()),
                ade=float(distance.mean()),half=float(distance[:,0].mean()),
                fde=float(distance[:,-1].mean()),p90=float(distance.mean(1).quantile(.9)))


def study(source):
    dest = OUT/('study-'+source)
    dest.mkdir(exist_ok=True)
    if (dest/'results.json').exists():
        raise FileExistsError('use a fresh output directory for a new study')
    torch.set_num_threads(2)
    es,d = load_data(source)
    mask = d['active'] & d['valid'].all(1)
    pid = mask & ~d['expert']
    speed = d['ego'][:,0]*12
    groups = dict(pid=pid,expert_fit=mask&d['expert']&d['trainable'],all=mask,
                  slow=pid&(speed<2),moving=pid&(speed>=2),
                  near_straight=pid&(d['y'][:,-1,1].abs()<=.25),
                  left=pid&(d['y'][:,-1,1]>.5),right=pid&(d['y'][:,-1,1]<-.5))
    for k,e in enumerate(es):
        groups[e['tag']] = mask & (d['cid']==k)
    result = dict(source=source,frames=len(mask),complete=int(mask.sum()),
                  active=int(d['active'].sum()),seeds=SEEDS,epochs=EPOCHS,batch=BATCH,
                  checkpoint=read(OUT/'cache.json')['checkpoint'] if source=='native' else None,
                  code={k:digest(Path(k).read_bytes()) for k in ('train_acs_v13.py','acs_v13.py')},
                  metrics={},fits={})
    predictions = dict(cv=reference(d['ego']),ctrv=reference(d['ego'],True))
    if 'original' in d:
        predictions['frozen_e2'] = d['original']
    for seed in SEEDS:
        for arm in MODELS:
            name = f'{arm}_{seed}'
            t = time.monotonic()
            pred,info = fit(arm,seed,d,source,dest)
            predictions[name] = pred
            result['fits'][name] = info
            print(name,'seconds',round(time.monotonic()-t,1),score(pred,d,pid),flush=True)
            atomic(dest/'interim.json',dict(source=source,completed=list(result['fits']),
                    scores={k:score(v,d,pid) for k,v in predictions.items()}))
    for name, pred in predictions.items():
        result['metrics'][name] = {k:score(pred,d,s) for k,s in groups.items()}
    with (dest/'frames.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['tag','frame','speed_mps','complete','reference_3s_y_m']+
                        [k+'_3s_y_error_m' for k in predictions])
        for i in range(len(mask)):
            writer.writerow([es[int(d['cid'][i])]['tag'],int(d['frame'][i]),float(speed[i]),int(mask[i]),
                float(d['y'][i,-1,1]) if mask[i] else '',
                *[float(v[i,-1,1]-d['y'][i,-1,1]) if mask[i] else '' for v in predictions.values()]])
    np.savez(dest/'trajectories.npz',**{k:v.numpy() for k,v in predictions.items()},
             truth=d['y'].numpy(),frame=d['frame'].numpy(),cid=d['cid'].numpy(),
             valid=mask.numpy(),expert=d['expert'].numpy(),speed=speed.numpy())
    atomic(dest/'results.json',result)
    atomic(dest/'progress.json',dict(state='done',frames=7073,complete=int(mask.sum())))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--source',required=True,choices=('lidar','native'))
    study(ap.parse_args().source)
