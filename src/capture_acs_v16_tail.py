"""Two train-only clip tails, frozen group 003. No gradient or state shared with the run."""
from pathlib import Path
from multiprocessing import get_context
import cv2
import sys
import torch
from acs_staged import amp, ROOT, read
from acs_v12_labels import Stream
from acs_v16 import attach, load_model

OUT=Path('/audit')


@torch.inference_mode()
def encode(tag):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    e=next(e for e in read(ROOT/'manifest.json')['train'] if e['tag']==tag)
    model,step,n=load_model(ROOT/'groups/group-003.pt',True)
    assert n==30000
    clip=Stream(e,1)
    assert clip.hold==0
    start=e['n']//10*10-40
    saved={}
    def stash(module,inputs):
        saved['hidden']=inputs[0]
    model.lanes.register_forward_pre_hook(stash)
    state=None
    for i in range(4):
        a=start+i*10
        raw,_,_,_,labels=clip.window(a,a+10,False)
        attach(e,raw)
        with amp('cpu'):
            out=model(raw,state,auxiliary=False)
        state=out['state']
        if i:
            keys=('centers','valid','mask','slot','links')
            y={k:labels[k].clone() for k in keys}
            assert out['available'].all() and y['valid'][:,0].any()
            assert not y['mask'][~y['valid'][:,0]].any()
            assert not y['links'][:,1].any()
            data=dict(tag=tag,offset=a,frames=[f.frame for f in raw[0]],labels=y,
                      tile=out['tile'].contiguous().clone(),step=step)
            path=OUT/f'{tag}-{i}.pt'
            assert not path.exists()
            torch.save(data,path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
        print(tag,i,a,int(labels['mask'].sum()),flush=True)
        del out
    return tag


if __name__=='__main__':
    with get_context('fork').Pool(2) as p:
        tags=sys.argv[1:] or ['expert-5','expert-348']
        assert set(tags)<={'expert-5','expert-348'}
        print(p.map(encode,tags))
