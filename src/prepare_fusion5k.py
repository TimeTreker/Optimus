"""Reproducible training-only clips and frozen, pre-attention DINOv3 features."""
from pathlib import Path
import json
import sys
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.utils.data import DataLoader
from bev_policy import relative_pose
from train_bev import read_sensors
from train_temporal_scene import build, weights, digest
from town15_scene_cache import read_rows
from town15_scene_targets import read, EGO_FILTER
from town15_fit_cache import atomic_json
from image_semantics import ImageSegmentationHead
from export_road_context import RoadContext
from prepare_town15_segmentation_targets import lane_quads, build_one

ROOT = Path('/run5')
ARCH = Path('/out')
VIEW = Path('/viewer')
CACHE = Path('/cache')
PRIOR = Path('/prior/full-town15-fit-rmDauu/joint-freespace-iyTt8L/fit')
SOURCE = ARCH/'balance-6/best.pt'
PIXEL = ARCH/'pixels/best.pt'
N = 5000
MANIFEST = read(CACHE/'manifest.json')
RIG = MANIFEST['sensor_rig']
KINDS = MANIFEST['classes']
LABELS = ('lane_geometry','lane_count','lane_links','styles','cells','points','motion','state',
          'topology','returns','road','future','divider')
def base_scene(checkpoint=SOURCE):
    args = SimpleNamespace(checkpoint=Path('/prior/town15-driving-overfit-EJ2ZUo/scene-speed/policy.pt'),
                           head=PRIOR/'freespace.pt',prior_policy=PRIOR/'policy.pt')
    model,_ = build(args)
    cuts = model.restore_scene(weights(checkpoint))
    assert model.prior and model.encoder.camera_lift is not None
    assert not any(hasattr(model.encoder,x) for x in ('head','speed_head','condition','temporal'))
    return model, cuts

def arr(name):
    return np.load(ROOT/(name+'.npy'), mmap_mode='r')

def allocate(name, shape, dtype):
    p = ROOT/(name+'.npy')
    if p.exists():
        x = np.load(p, mmap_mode='r+')
        assert x.shape == shape and x.dtype == dtype
        return x
    return np.lib.format.open_memmap(p, mode='w+', dtype=dtype, shape=shape)

def clips():
    inv=read(ARCH/'inventory.json')
    sig=read(ARCH/'extra/complete.json')['identity']
    assert sig['inventory']==digest(ARCH/'inventory.json') and sig['ego_filter']==EGO_FILTER
    assert MANIFEST['map_sha256']==inv['map_sha256']
    source={p.stem:np.load(p,mmap_mode='r') for p in (ARCH/'extra').glob('*.npy')}
    assert source['supported'].all()
    validation={r['path_id'] for r in inv['pixel_validation']}
    starts=np.cumsum([0]+[r['samples'] for r in inv['routes']])
    # Balance positive examples and ordinary stretches without consulting predictions.
    kinds=['stop_line','traffic_control_signal','crosswalk','direction_arrow','stop_slow_marking']
    presence=np.stack([source['paint_cells'][:,0]>=0 if k=='stop_line' else
                       source['cells'][:,KINDS.index(k),0]>=0 for k in kinds],axis=1)
    rng=np.random.default_rng(151214)
    pool=[]
    for j,r in enumerate(inv['routes']):
        if not r['masks'] or r['path_id'] in validation or r['samples']<100 or r['min_distance_m']<68: continue
        a,b=starts[j:j+2]
        assert str(r['directory']).startswith('/out/captures/train/') and 'pixelval' not in r['directory']
        for s in np.unique(np.linspace(a,b-100,6,dtype=int)):
            freq=presence[s:s+100].mean(0)
            pool.append((j,int(s),freq,rng.random(),r))
    chosen=[]
    used=set()
    for key in list(range(5))*7+[None]*15:
        def priority(one):
            _,_,freq,noise,_=one
            return (freq[key]+.25*freq.mean()+.25*noise if key is not None else noise)
        one=max((x for x in pool if x[4]['path_id'] not in used),key=priority)
        used.add(one[4]['path_id'])
        chosen.append(one)
    samples=[]
    for j,s,_,_,route in sorted(chosen,key=lambda z:z[1]):
        directory=Path(route['directory'])
        rows,_=read_rows(directory,route['samples_sha256'],True)
        for k in range(100):
            loc=s+k
            pos=int(loc-starts[j])
            row=rows[pos]
            prev=max(int(source['previous'][loc]),s)
            assert source['route'][loc]==j and row['frame']==source['frame'][loc]
            motion=relative_pose(rows[int(prev-starts[j])],row)
            if prev==source['previous'][loc]:
                assert np.allclose(motion,source['motion'][loc],atol=1.e-5)
            samples.append(dict(index=loc, route=route['route'], folder=str(directory), frame=row['frame'],
                                path_id=route['path_id'],weather=route['weather'],previous=len(samples)+prev-loc,
                                motion=motion.tolist(),files=row['files'],label_pose=row['label_pose']))
    ids=np.array([x['index'] for x in samples])
    assert len(set((r['route'],r['frame']) for r in samples))==N==len(np.unique(ids))
    assert all(samples[x['previous']]['route']==x['route'] for x in samples)
    for name in LABELS:
        data=source[name][ids]
        if name=='cells': data[:,KINDS.index('stop_line')]=source['paint_cells'][ids]
        if name=='points': data[:,KINDS.index('stop_line'),:,:2]=source['paint_points'][ids]
        if name=='motion': data[:]=[x['motion'] for x in samples]
        np.save(ROOT/(name+'.npy'),data)
    info=dict(samples=N,clips=len(used),frames_per_clip=100,inventory=sig['inventory'],
              source=digest(SOURCE),pixel=digest(PIXEL),seed=151214,
              positive_frames=dict(zip(kinds,presence[ids].sum(0).tolist())),
              min_distance_m=min(x[-1]['min_distance_m'] for x in chosen))
    atomic_json(ROOT/'samples.json',samples)
    atomic_json(ROOT/'info.json',info)
    print(info,flush=True)
    return samples

class Sensors:
    def __init__(self,samples):
        self.samples=samples
        context=RoadContext(Path('/maps/Town15.xodr').read_text())
        assert context.map_sha256==MANIFEST['map_sha256']
        lanes, stripes=lane_quads(context)
        self.geometry=lanes,cKDTree(lanes.mean(1)[:,:2]),stripes,cKDTree(stripes.mean(1)[:,:2])
    def __len__(self): return len(self.samples)
    def __getitem__(self,i):
        row=self.samples[i]
        folder=Path(row['folder'])
        rgb,lidar=read_sensors(folder,row,RIG,True,(480,270))
        job=dict(files={'front':dict(rgb=row['files']['front'],mask=row['files']['semantic_front'])},pose=row['label_pose'])
        label=build_one((folder,None,job,'front',RIG['front'],*self.geometry,{},set()))
        return rgb,lidar,label

def prepare():
    if (ROOT/'sensors.json').exists(): return
    rows=read(ROOT/'samples.json') if (ROOT/'info.json').exists() else clips()
    loader=DataLoader(Sensors(rows),batch_size=16,num_workers=8,prefetch_factor=2)
    out={}
    offset=0
    for batch in loader:
        n=len(batch[0])
        for key,tensor in zip(('rgb','lidar','mask'),batch):
            v=tensor.numpy()
            if key not in out: out[key]=allocate(key,(N,*v.shape[1:]),v.dtype)
            out[key][offset:offset+n]=v
        offset+=n
        if offset%320==0 or offset==N:
            atomic_json(ROOT/'prepared.json',dict(frames=offset))
            print('sensors',offset,flush=True)
    assert offset==N
    for v in out.values():v.flush()
    atomic_json(ROOT/'sensors.json',dict(frames=N,front_signal_frames=int((out['mask']==6).any((1,2)).sum())))

@torch.inference_mode()
def encode(device):
    import time
    if (ROOT/'encoded.json').exists():return
    model,_=base_scene()
    enc=model.encoder.eval().to(device)
    seg=ImageSegmentationHead.from_checkpoint(weights(PIXEL)).eval().to(device)
    enc.image.cpu_bf16=seg.encoder.cpu_bf16=device=='cpu'
    out={}
    start=read(ROOT/'encoding.json')['frames'] if (ROOT/'encoding.json').exists() else 0
    while not (ROOT/'prepared.json').exists(): time.sleep(3)
    raw=arr('rgb')
    step=16 if device=='cuda' else 8
    for i in range(start,N,step):
        end=min(i+step,N)
        while read(ROOT/'prepared.json')['frames']<end:time.sleep(2)
        rgb=torch.tensor(raw[i:end],device=device).float()/255.
        feat=enc.encode_camera_images(rgb.flatten(0,1)).unflatten(0,(len(rgb),4))
        tex,late=seg.encode(rgb[:,0])
        for name,tensor in [('dino',feat),('seg_tex',tex),('seg_late',late)]:
            x=tensor.half().cpu().numpy()
            if not np.isfinite(x).all(): raise ValueError(name)
            if name not in out: out[name]=allocate(name,(N,*x.shape[1:]),x.dtype)
            out[name][i:end]=x
        if end%160==0 or end==N:
            for a in out.values():a.flush()
            atomic_json(ROOT/'encoding.json',dict(frames=end))
            print('frozen dino',end,flush=True)
    atomic_json(ROOT/'encoded.json',dict(frames=N,device=device,pre_attention=True))

if __name__=='__main__':
    torch.set_num_threads(16 if sys.argv[1]=='encode' else 2)
    if sys.argv[1]=='prepare':prepare()
    else: encode(sys.argv[2])
