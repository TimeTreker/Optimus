"""Separate the dependence on the current key/value content from the cross-camera path."""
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
MODES=('normal','stale','stale_keys','stale_values','self')


def init():
    global net, sensor
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net,step=load_checkpoint(WEIGHTS)
    assert step==TARGET and not net.training and net.camera_map is None
    sensor=Sensors()


def pool(mode,anchor):
    def before(module,args):
        q,k,v=args
        assert k is v and k.size(1)==252 and q.size(1)==336
        if mode!='self':
            # Same other-camera patch identities, from one earlier sample in this recording.
            past=anchor.repeat(len(k)//4,1,1)
            return q,k if mode=='stale_values' else past,v if mode=='stale_keys' else past
        else:
            context=F.avg_pool2d(q.transpose(1,2).unflatten(-1,(14,24)),2).flatten(2).transpose(1,2)
        return q,context,context
    return before


@torch.inference_mode()
def panel(e):
    lift=net.scene.encoder.camera_lift
    clip=Clip(e,sensor,inputs_only=True)
    start=94 if e['tag']=='dev-308' else (clip.size-24)//2
    assert 0<=start<=clip.size-24
    assert start>=12
    cold=clip.batch(start-12,start-11,'cpu')
    saved=[]
    hook=lift.view_attention.register_forward_pre_hook(lambda m,args:saved.append(args[1].clone()))
    net(cold,None)
    hook.remove()
    anchor=saved[0][-4:].clone()
    assert anchor.shape==(4,252,64)
    memory={k:None for k in MODES}
    direct={k:Counter() for k in MODES}
    counts={k:Counter() for k in MODES}
    for a in range(start,start+24,8):
        x=clip.batch(a,a+8,'cpu')
        for mode in MODES:
            hook=None
            if mode!='normal':
                hook=lift.view_attention.register_forward_pre_hook(pool(mode,anchor))
            try:
                out=net(x,memory[mode])
            finally:
                if hook is not None:
                    hook.remove()
            memory[mode]=out['memory']
            for i in range(8):
                graph=net.scene.traffic.graph.decode(out['fused']['traffic']['lanes'],i)
                truth=ref(e,a+i,clip.rows[a+i]['frame'])
                current=net.scene.traffic.graph.decode(out['direct']['traffic']['lanes'],i)
                direct[mode].update(pack(current,truth)['counts'])
                counts[mode].update(pack(graph,truth)['counts'])
    print('checked',e['tag'],start,flush=True)
    return dict(tag=e['tag'],sha=e['sha'],start=start,counts=counts,direct=direct,anchor=start-12)


def run():
    dev=splits()[1]
    sha=digest(WEIGHTS)
    assert sha==load(WEIGHTS.parent/'viewer/query.json')['model']
    clips=[next(e for e in dev if e['tag']=='dev-308')]+[e for e in dev if e['tag']!='dev-308'][::6][:7]
    with ProcessPoolExecutor(4,initializer=init) as pool:
        entries=list(pool.map(panel,clips))
    result={}
    now={}
    for name in MODES:
        totals=Counter()
        for e in entries:
            totals.update(e['counts'][name])
        result[name]=report(totals)
        d=Counter()
        for e in entries:
            d.update(e['direct'][name])
        now[name]=report(d)
        assert totals['frames']==192
    atomic_json(Path('/joint/viewer/context-age.json'),dict(model=sha,step=TARGET,summary=result,direct=now,clips=entries))
    print('verified',result)


if __name__=='__main__':
    run()
