"""Capture immutable branch inputs for paired offline lane-head interventions."""
from pathlib import Path
from multiprocessing import get_context
import time
import sys
import cv2
import torch
from acs_staged import amp, ROOT, WEB, read
from acs_v12_labels import Stream
from acs_v16 import attach, load_model
from acs_v12_review import tracks, map_score
from collections import Counter

OUT=Path('/audit')


@torch.inference_mode()
def capture(group):
    later='later' in sys.argv
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    meta=read(WEB/'group-results.json')[group-1]
    model,step,n=load_model(ROOT/'groups'/f'group-{group:03}.pt',True)
    assert (step,n)==(meta['steps'],meta['trained'])
    entries={e['tag']:e for e in read(ROOT/'manifest.json')['dev']}
    saved={}
    def stash(module,inputs):
        saved['hidden']=inputs[0]
    model.lanes.register_forward_pre_hook(stash)
    started=time.monotonic()
    for tag in (['dev-119','dev-212'] if later else ['dev-691','dev-26','dev-119','dev-212']):
        e=entries[tag]
        clip=Stream(e,0)
        start=150 if later else 0
        state=None
        if later:
            previous=clip.window(start-10,start,False)[0]
            attach(e,previous)
            with amp('cpu'):
                state=model(previous,None,auxiliary=False)['state']
        a,b,(raw,_,_,_,labels)=next(clip.batches(offset=start,n=10,learn=False))
        assert a==start and b-a==10
        attach(e,raw)
        with amp('cpu'):
            out=model(raw,state,auxiliary=False)
        if later:
            tag=tag+'-150'
        ref={k:labels[k].clone() for k in ('centers','valid','mask','slot','links')}
        c=Counter()
        for i in range(b-a):
            lanes,edges,_=tracks(model,out,i)
            map_score(c,lanes,edges,labels,i)
        batch=dict(group=group,tag=tag,frames=[f.frame for f in raw[0]],
                   hidden=saved['hidden'].contiguous().clone(),feature=out['feature'].contiguous().clone(),
                   labels=ref,summary=dict(c),gates=out['gates'].float().mean(1),step=step)
        dest=OUT/f'{tag}-g{group}.pt'
        assert not dest.exists()
        torch.save(batch,dest.with_suffix('.tmp'))
        dest.with_suffix('.tmp').replace(dest)
        print(group,tag,batch['frames'][0],dict(c),round(time.monotonic()-started,1),flush=True)
        del out,batch
    return group


if __name__=='__main__':
    with get_context('fork').Pool(3) as pool:
        print('DONE',pool.map(capture,[3,4,5]))
