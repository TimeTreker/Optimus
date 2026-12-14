"""Diagnostic only, based on the replay's quantized geometry. Never count fragments as full lanes."""
from collections import Counter
import gzip,json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
out=Path('/align')
def score(p,y):
    v=np.asarray(p).reshape(-1,12,2)
    d=np.linalg.norm(v[:,None]-y[None],axis=-1).mean(-1)
    a,z=linear_sum_assignment(d)
    return int((d[a,z]<=100).sum())
def supported(p,y):
    if not p or not len(y):return 0
    # Compare to one directed reference at a time, allowing different endpoint extents.
    z=np.array(p)
    u=np.diff(y,axis=1)
    length=np.linalg.norm(u,axis=2)
    u=u/np.maximum(.001,length[:,:,None])
    r=z[:,None,:,None]-y[None,:,:-1][:,:,None]
    d=r-u[None,:,None]*np.clip(np.sum(r*u[None,:,None],axis=-1),0,length[None,:,None])[...,None]
    tangent=np.gradient(z,axis=1)
    tangent/=np.maximum(.001,np.linalg.norm(tangent,axis=-1,keepdims=True))
    good=(np.linalg.norm(d,axis=-1)<=100)&((tangent[:,None,:,None]*u[None,:,None]).sum(-1)>.707107)
    return int((good.any(-1).sum(-1)>=10).any(-1).sum())

tot=Counter()
for c in range(50):
    with gzip.open(out/f'stable-{c:02d}.gz','rt') as f:data=json.load(f)
    for j in [39,69]:
        f=data[j];y=np.array(f['ref'],float).reshape(-1,12,2)
        fr=f['now']['fragments'];lanes=[l['p'] for l in f['now']['lanes']]
        tot.update(fragments=len(fr),supported=supported(fr,y),pred=len(lanes),tp=score(lanes,y),
                   all_tp=score(lanes+fr,y),target=len(y))
print(tot)
(out/'fragments.json').write_text(json.dumps(dict(tot),indent=2))
