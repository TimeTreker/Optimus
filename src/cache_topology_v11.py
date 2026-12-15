"""Frozen MetisBEV lane observations for a path-disjoint topology refit."""
import os
import sys
import time
import multiprocessing as mp
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from prepare_fusion5k import (ARCH, ROOT, SOURCE, base_scene, read, atomic_json,
                              EGO_FILTER, digest, MANIFEST)
from topology_v5_data import check, OUT

CACHE = ARCH/'extra'
BATCH = 24
CHUNK = 6144
THREADS = 23
DT = np.dtype([('center','f4',(64,12,2)), ('confidence','f4',(64,)),
               ('edges','u1',(64,8))])


def data(k):
    return np.load(CACHE/(k+'.npy'), mmap_mode='r')


def audit():
    check()
    m = read(CACHE/'complete.json')
    inv = read(ARCH/'inventory.json')
    lock = read(Path('/locks.json'))
    assert len(lock['sites'])==6 and lock['map_sha256']==inv['map_sha256']==MANIFEST['map_sha256']
    assert m['identity']['inventory']==digest(ARCH/'inventory.json') and m['identity']['smoke']==0
    assert m['identity']['checkpoint']==digest(Path('/prior/town15-driving-overfit-EJ2ZUo/scene-speed/policy.pt'))
    assert m['identity']['ego_filter']==EGO_FILTER
    r = inv['routes']
    assert len(set(a['samples_sha256'] for a in r))==len(r)==len(set(a['route'] for a in r))
    held = {a['path_id'] for a in inv['pixel_validation']}
    original = {s['path_id'] for s in read(ROOT/'samples.json')}
    assert len(original)==50
    paths = sorted({a['path_id'] for a in r} - original - held)
    assert None not in paths
    rng = np.random.default_rng(151221)
    rng.shuffle(paths)
    val = set(paths[:22])
    test = set(paths[22:44])
    train = set(paths[44:])
    route,frame,prev,ok,motion = map(data,('route','frame','previous','supported','motion'))
    assert ok.all() and len(ok)==len(frame)==m['supported']==m['frames']
    assert (route[prev]==route).all() and np.isfinite(motion).all()
    assert np.all((prev>=0)&(prev<=np.arange(len(route))))
    part = np.zeros(len(route),np.uint8)
    stops = np.cumsum([0]+[a['samples'] for a in r])
    rows = []
    for j,a in enumerate(r):
        start,end = stops[j:j+2]
        assert a['min_distance_m']>=68 and a['route'] not in lock['sites']
        assert np.all(route[start:end]==j) and np.all(np.diff(frame[start:end])>0)
        assert np.all(prev[start:end]==np.maximum(start,np.arange(start,end)-4))
        p = a['path_id']
        k = 1 if p in train else 2 if p in val else 3 if p in test else 0
        part[start:end]=k
        rows.append(dict(route=a['route'],path=p,split=k,begin=int(start),end=int(end)))
    assert stops[-1]==len(ok) and np.array_equal(part[prev],part)
    counts = np.bincount(part).tolist()
    assert counts[1]>=300000 and min(counts[2:])>0
    summary = dict(source=digest(SOURCE),identity=m['identity'],frames=counts,
                   paths=[len(original),len(train),len(val),len(test)],
                   routes=np.bincount([a['split'] for a in rows]).tolist(),
                   nearest=min(a['min_distance_m'] for a in r), locked=len(lock['sites']))
    np.save(OUT/'split.npy',part)
    atomic_json(OUT/'split.json',dict(summary=summary,routes=rows))
    atomic_json(OUT/'viewer'/'split.json',summary)
    print(summary)


def start():
    global model,bev,detail,motion,prev
    torch.set_num_threads(1)
    model,_ = base_scene()
    model.eval().requires_grad_(False)
    assert model.traffic.graph.decode_thresholds==dict(lane_threshold=.35,edge_threshold=.7)
    assert model.traffic.readout_gain==.25
    bev,detail,motion,prev=map(data,('bev','detail','motion','previous'))


@torch.inference_mode()
def raw(ids):
    pair = np.stack((prev[ids],ids),axis=1)
    x = torch.from_numpy(bev[pair]).float()
    y = torch.from_numpy(detail[pair]).float()
    dx = torch.from_numpy(motion[ids])
    shared,fine = model.encoder.align_bev_history(x,y,dx,use_odometry_prior=True)
    joint = torch.cat((shared,F.avg_pool2d(fine,2)),1)
    hidden = shared + model.traffic.readout_gain*model.traffic.fusion(joint)
    pred = model.traffic.graph(hidden,fine)
    assert all(torch.isfinite(pred[k]).all() for k in ('center','presence','edges'))
    z = np.empty(len(ids),dtype=DT)
    z['center'] = pred['center'].numpy()
    z['confidence'] = pred['presence'].sigmoid().numpy()
    links = pred['edges'].sigmoid().numpy()>=.7
    valid = z['confidence']>=.35
    links &= valid[:,None,:]&valid[:,:,None]&~np.eye(64,dtype=bool)
    z['edges'] = np.packbits(links,axis=2)
    return z


def run_batch(ids):
    return ids,raw(ids)


def pilot():
    ids = np.flatnonzero(np.load(OUT/'split.npy')==1)[:240]
    start()
    t = time.monotonic()
    a = np.concatenate([raw(i) for i in np.split(ids,10)])
    b = raw(ids[:4])
    for k in ('center','confidence'):
        np.testing.assert_allclose(a[:4][k],b[k],atol=.0002)
    assert np.array_equal(a[:4]['edges'],b['edges'])
    summary = dict(frames=len(a),seconds=time.monotonic()-t,
                   lanes=int((a['confidence']>=.35).sum()),links=int(np.unpackbits(a['edges']).sum()))
    print(summary)
    atomic_json(OUT/'pilot.json',summary)


def encode():
    assert read(OUT/'pilot.json')['lanes']>0
    split = np.load(OUT/'split.npy')
    ids = np.flatnonzero(split)
    status = OUT/'encoded.json'
    signature = dict(split=digest(OUT/'split.json'),model=digest(SOURCE))
    assert signature['model']==read(OUT/'split.json')['summary']['source']
    state = read(status) if status.exists() else dict(identity=signature,done=0,seconds=0)
    assert state['identity']==signature
    if state['done']==len(ids):
        return
    start()
    # RAM-backed file pages are shared across CPU workers. Keep HDD access sequential.
    file = OUT/'raw.npy'
    mode = 'r+' if file.exists() else 'w+'
    assert mode=='r+' or not state['done']
    z = np.lib.format.open_memmap(file,mode=mode,shape=(len(split),),dtype=DT)
    assert z.shape==split.shape and z.dtype==DT
    t = time.monotonic()
    with mp.get_context('fork').Pool(THREADS) as pool:
        for i in range(state['done'],len(ids),CHUNK):
            batch = ids[i:i+CHUNK]
            for a,b in pool.imap_unordered(run_batch,[batch[j:j+BATCH] for j in range(0,len(batch),BATCH)]):
                z[a]=b
            z.flush()
            elapsed = time.monotonic()-t + state['seconds']
            report = dict(identity=signature,done=i+len(batch),total=len(ids),seconds=elapsed)
            atomic_json(status,report)
            atomic_json(OUT/'viewer'/'encoded.json',report)
            print('encoded',report['done'],len(ids),'seconds',round(elapsed,1),flush=True)


if __name__=='__main__':
    {'audit':audit,'pilot':pilot,'encode':encode}[sys.argv[1]]()
