"""Read-only sanity check against the exact local baseline and a saved V1.2 step."""
import json
import numpy as np
import torch
from acs_native_data import ROOT,read
from acs_v12_local import LocalClip
from acs_v12_review import baseline,REF
from train_acs_v12 import config,MODULES,signature


def main():
    torch.set_num_threads(4)
    m,base=config()
    assert read(ROOT/'web/pilot.json')['source']==signature()
    assert not any(e['name']=='dev' for e in m['train'])
    errors=[]
    for e in m['dev']:
        clip=LocalClip(e,0)
        p,active=baseline(e,clip)
        ok=clip.valid.all(1)&active
        errors.append(np.linalg.norm(p[ok].astype('f8')-clip.labels[ok],axis=-1))
        with np.load(REF/(e['tag']+'.npz'),allow_pickle=False) as z:
            assert np.array_equal(clip.times,z['cap'])
    err=np.concatenate(errors)
    assert len(err)==8265 and abs(err.mean()-base['scores'][1]['ade'])<1e-6
    assert abs(err[:,-1].mean()-base['scores'][1]['fde'])<1e-6
    print('dev: 9598 complete:',len(err),'V1.1',err.mean(),err[:,-1].mean())
    start=torch.load(ROOT/'start.pt',weights_only=True,map_location='cpu')
    ckpt=torch.load(ROOT/'latest.pt',weights_only=True,map_location='cpu')
    assert start['arch']==ckpt['arch'] and ckpt['spec']['source']==signature()
    change={}
    for k,x in ckpt['model'].items():
        group=k.split('.')[0]
        diff=float((x-start['model'][k]).abs().max())
        assert np.isfinite(diff)
        change[group]=max(change.get(group,0.),diff)
    assert all(change[k]>0 for k in MODULES)
    assert all(any(not torch.equal(x,start['model'][k]) for k,x in ckpt['model'].items()
                   if k.startswith(f'visual.blocks.{i}.')) for i in range(12))
    print('step',ckpt['progress']['steps'],'changed',json.dumps(change))


if __name__=='__main__':
    main()
