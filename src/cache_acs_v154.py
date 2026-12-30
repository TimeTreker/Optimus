"""Extract V1.53 read features with bounded windows and no teacher control inputs."""
import cv2
import time
import sys
import torch
import numpy as np
from data_acs_v154 import OLD, OUT, WEB, Capture, burst, read
from train_acs_v153 import network, FIELDS, atomic
from cache_acs_v13 import pool_inputs


@torch.no_grad()
def cache(device,mode,pilot=False):
    net=network(device,path=OLD/'model.pt').eval()
    torch.set_num_threads(7)
    cv2.setNumThreads(1)
    sites=read(OUT/'corridors.json')
    start=time.monotonic()
    dest=OUT/'features'
    dest.mkdir(exist_ok=True)
    history=[]
    for site in sites[:1 if pilot else None]:
        for variant in ('launch','recover'):
            path=OUT/mode/(site['tag']+'-'+variant)/'record.json'
            while not path.exists():
                if time.monotonic()-start>2000:
                    raise RuntimeError(str(path))
                time.sleep(2)
            if not read(path)['stats']['valid']:
                continue
            c=Capture(site,mode,variant)
            target=dest/(c.e['tag']+'.npz')
            if target.exists() and not pilot:
                history.append(dict(tag=c.e['tag'],frames=36))
                continue
            parts=[]
            state=None
            for k in range(0,6 if pilot else 36,6):
                raw,y,v=burst(c,k,6)
                with torch.autocast(device,dtype=torch.bfloat16):
                    o=net(raw,state,expose_read=True)
                    state=o['state']
                    X,age,_,ego,route=o['read']
                    flow=o['flow']
                    ctx=torch.cat([o['surface'].softmax(-1),flow[...,:1].sigmoid(),flow[...,1:]/16],-1)
                    value,ages,context=pool_inputs(X,age,ctx)
                    assert o['available'].all() and v.all()
                    parts.append([a.float().cpu().numpy() for a in
                                  (value,ages,ego,route,context,y,v,o['xy'])])
                    del o,X,ctx,flow
            pack={key:np.concatenate(values) for key,values in zip((*FIELDS,'y','valid','v153'),zip(*parts))}
            assert all(np.isfinite(a).all() for a in pack.values())
            pack['valid']=pack['valid'].astype(bool)
            if not pilot:
                temp=target.with_suffix('.tmp.npz')
                np.savez(temp,**pack)
                temp.replace(target)
            row=dict(tag=c.e['tag'],frames=len(pack['y']),split=site['split'],
                     truth=float(pack['y'][0,1,0]),pred=float(pack['v153'][0,1,0]),
                     elapsed=time.monotonic()-start)
            history.append(row)
            print(row)
            atomic(WEB/('preflight.json' if pilot else 'cache-'+mode+'.json'),dict(records=history))


if __name__=='__main__':
    cache(*sys.argv[1:3],pilot=len(sys.argv)>3)
