"""Freeze only the sensor path. No supervision is passed to the local memory."""
import json
import gzip
import time
from pathlib import Path
import numpy as np
import torch
from bev_policy import relative_pose
from prepare_fusion5k import ROOT, ARCH, N, read_rows, read, atomic_json, digest, base_scene, KINDS, weights
from train_fusion5k import Frames, ALL, chunks
from traffic_vectors import SIZE

WORK=Path('/mem')
CKPT=ROOT/'fit/best.pt'
from temporal_map_feedback import FLOOR,decode_observation

def steps(samples):
    inventory={e['directory']:e for e in read(ARCH/'inventory.json')['routes']}
    result=[]
    for i in range(0,N,100):
        folder=Path(samples[i]['folder'])
        rows,_=read_rows(folder,inventory[str(folder)]['samples_sha256'],True)
        lookup={r['frame']:r for r in rows}
        prev=None
        for row in samples[i:i+100]:
            now=lookup[row['frame']]
            assert row['folder']==str(folder)
            dt=0. if prev is None else now['sim_time_s']-prev['sim_time_s']
            assert prev is None or .099<dt<.101
            result.append([dt,*relative_pose(prev or now,now).tolist()])
            prev=now
    return np.array(result,'f4')

def load_clip(c):
    with gzip.open(WORK/('raw-%02d.json.gz'%c),'rt') as f:return json.load(f)

@torch.inference_mode()
def capture():
    torch.set_num_threads(16)
    torch.backends.mha.set_fastpath_enabled(False)
    sig=read(ROOT/'verification.json')['fit']
    report=read(ROOT/'fit/report.json')
    assert sig['epoch']==report['best_epoch']==17 and digest(CKPT)==sig['sha256']
    assert digest(ROOT/'samples.json')==report['manifest']
    data=Frames('cpu')
    assert len({(e['route'],e['frame']) for e in data.rows})==N
    assert len({e['path_id'] for e in data.rows})==50
    assert all(e['previous']//100==i//100 and e['previous']<=i for i,e in enumerate(data.rows))
    scene,cuts=base_scene(CKPT)
    scene.to(memory_format=torch.channels_last).eval().requires_grad_(False)
    assert set(cuts)==set(KINDS)
    meta=dict(checkpoint=sig['sha256'],manifest=report['manifest'],frames=N,cuts=cuts,order=list(cuts),floor=FLOOR)
    print(meta,flush=True)
    if (WORK/'observations.json').exists():
        assert read(WORK/'observations.json')==meta
        return
    np.save(WORK/'steps.npy',steps(data.rows))
    cache={}
    def tap(_,args):
        cache['features']=args[0].detach()
    hook=scene.traffic.vector.outputs['traffic_control_signal'].register_forward_pre_hook(tap)
    def create(name,ch):
        return np.lib.format.open_memmap(WORK/(name+'.npy'), mode='w+', dtype='f2',shape=(N,ch,*SIZE))
    feat,conf=create('features',24),create('scores',len(cuts))
    started=time.monotonic()
    items=[]
    for idx in chunks(ALL,20):
        batch={k:data.take(k,idx) for k in ('motion','returns')}
        out=data.fusion(scene,idx,batch)
        objects,graphs,scores=decode_observation(scene,out,cuts)
        feat[idx]=cache.pop('features').float().numpy()
        conf[idx]=scores.numpy()
        for vec,graph in zip(objects,graphs):
            items.append([vec,graph])
        if len(items)==100:
            clip=int(idx[-1])//100
            with gzip.open(WORK/('raw-%02d.json.gz'%clip),'wt',compresslevel=1) as stream:
                json.dump(items,stream,separators=(',',':'),allow_nan=False)
            if clip%5==0 or clip==49:print(clip+1,'of 50',sum(len(x[0]) for x in items),'proposals',round(time.monotonic()-started,1),flush=True)
            items=[]
    hook.remove()
    feat.flush();conf.flush()
    atomic_json(WORK/'observations.json',meta)
if __name__=='__main__':capture()
