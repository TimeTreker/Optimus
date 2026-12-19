"""Frozen same-frame context ablations using the existing independent 8 x 24 diagnostic panel."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

from check_metis_query import digest, load
from score_metis_query import Clip, Sensors, TARGET, splits, ref, pack, report, load_checkpoint
from town15_fit_cache import atomic_json

WEIGHTS=Path('/previous/query.pt')
MODES=('normal','three','average','self','off')


def init():
    global net, sensor
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net,step=load_checkpoint(WEIGHTS)
    assert step==TARGET and not net.training and net.camera_map is None
    sensor=Sensors()


def pool(mode):
    def before(module,args):
        q,k,v=args
        assert k is v and k.size(1)==252 and q.size(1)==336
        if mode=='three':
            context=v.unflatten(1,(3,84)).mean(2)
        elif mode=='average':
            # A single value yields the same result for all queries. No Q/K matching required.
            context=v.mean(1,keepdim=True)
        elif mode=='self':
            context=F.avg_pool2d(q.transpose(1,2).unflatten(-1,(14,24)),2).flatten(2).transpose(1,2)
        else:
            raise ValueError(mode)
        return q,context,context
    return before


@torch.inference_mode()
def panel(e):
    lift=net.scene.encoder.camera_lift
    clip=Clip(e,sensor,inputs_only=True)
    start=94 if e['tag']=='dev-308' else (clip.size-24)//2
    assert 0<=start<=clip.size-24
    memory={k:None for k in MODES}
    counts={k:Counter() for k in MODES}
    for a in range(start,start+24,8):
        x=clip.batch(a,a+8,'cpu')
        for mode in MODES:
            hook=None
            if mode=='off':
                hook=lift.view_attention.register_forward_hook(lambda m,args,out:(torch.zeros_like(out[0]),None))
            elif mode!='normal':
                hook=lift.view_attention.register_forward_pre_hook(pool(mode))
            try:
                out=net(x,memory[mode])
            finally:
                if hook is not None:
                    hook.remove()
            memory[mode]=out['memory']
            for i in range(8):
                graph=net.scene.traffic.graph.decode(out['fused']['traffic']['lanes'],i)
                truth=ref(e,a+i,clip.rows[a+i]['frame'])
                counts[mode].update(pack(graph,truth)['counts'])
    print('checked',e['tag'],start,flush=True)
    return dict(tag=e['tag'],sha=e['sha'],start=start,counts=counts)


def run():
    dev=splits()[1]
    sha=digest(WEIGHTS)
    assert sha==load(WEIGHTS.parent/'viewer/query.json')['model']
    clips=[next(e for e in dev if e['tag']=='dev-308')]+[e for e in dev if e['tag']!='dev-308'][::6][:7]
    with ProcessPoolExecutor(4,initializer=init) as pool:
        entries=list(pool.map(panel,clips))
    result={}
    for name in MODES:
        totals=Counter()
        for e in entries:
            totals.update(e['counts'][name])
        result[name]=report(totals)
        assert totals['frames']==192
    atomic_json(Path('/joint/viewer/context-panel.json'),dict(model=sha,step=TARGET,summary=result,clips=entries))
    print('verified',result)


if __name__=='__main__':
    run()
