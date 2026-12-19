"""First-stage replay on CPU while other projects occupy the GPU."""
from copy import deepcopy
import multiprocessing as mp
import numpy as np
import sys
import torch
import torch.nn.functional as F
from train_metis_head_b import OUT,WEB,base_scene,read,atomic_json,digest,groups,source,PointLaneHead
from predict_metis_heads import manifests,pack
from score_metis_v2 import measure

HERE=OUT/'absite'


@torch.inference_mode()
def emit(job):
    name,(tag,ids,prev,motion,t)=job
    assert np.all((prev>=ids[0])&(prev<=ids))
    bev,detail=buffers[name]
    def forward(i,p,m):
        batches=[]
        for loc in range(0,len(i),32):
            sl=slice(loc,loc+32)
            pair=np.column_stack([p[sl],i[sl]])
            x,y=scene.encoder.align_bev_history(torch.from_numpy(bev[pair]).float(),
                     torch.from_numpy(detail[pair]).float(),torch.tensor(m[sl]).float(),use_odometry_prior=True)
            x=x+scene.traffic.readout_gain*scene.traffic.fusion(torch.cat([x,F.avg_pool2d(y,2)],1))
            batches.append(np.stack([pack(head(x,y)) for head in heads]))
        return np.concatenate(batches,axis=1)
    payload=dict(normal=forward(ids,prev,motion),pose=t,ids=ids)
    for cut in ((30,60) if name=='old' else (30,)):
        sl=slice(cut+20,cut+36)
        post=ids[sl]
        prior=prev[sl].copy()
        dx=motion[sl].copy()
        cold=(prior<post[0])|(np.arange(len(prior))<4)
        prior[cold]=post[cold]
        dx[cold]=0.
        assert (prior>=post[0]).all() and (prior<=post).all()
        payload[str(cut)]=forward(post,prior,dx)
    np.savez(HERE/'predictions'/(tag+'.npz'),**payload)
    return len(ids)


def run():
    global buffers,scene,heads
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    scene,_=base_scene()
    scene.eval().requires_grad_(False)
    base=scene.traffic.graph
    info=read(OUT/'ranked.json')
    assert info['audit']==digest(OUT/'audit.json')
    heads=[base,deepcopy(base),PointLaneHead(base)]
    for j,h in enumerate(heads[1:]):
        p=OUT/f"head-{j}-{info['selected'][j]:02}.pt"
        assert digest(p)==info['sha'][j]
        h.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
        h.eval().requires_grad_(False)
    names=('held','fresh','old')
    buffers={n:(source(n)('bev'),source(n)('detail')) for n in names}
    (HERE/'predictions').mkdir(exist_ok=True,parents=True)
    parts=groups()
    counts={}
    with mp.get_context('fork').Pool(14) as pool:
        for name in names:
            counts[name]=sum(pool.imap(emit,[(name,t) for t in manifests(name,parts)]))
            print(name,counts[name])
    assert list(counts.values())==[9857,12804,5000]
    atomic_json(HERE/'predicted.json',dict(counts=counts,choices=[digest(OUT/'ranked.json')]))


if __name__=='__main__':
    run()
