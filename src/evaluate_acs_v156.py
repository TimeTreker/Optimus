"""Paired open-loop scoring. Labels and future poses only enter after model readout."""
import hashlib
from pathlib import Path
import sys
import time
import numpy as np
import torch
from data_acs_v156 import OUT, WEB, OLD, MODELS, N, WINDOW, starts, bends, fresh, burst
from train_acs_v153 import network,examples,windows,atomic
from train_acs_v156 import loss_terms,curvature,segments
from acs_native_data import read


def metrics(x,y,valid,speed):
    x,y=x.float(),y.float()
    full=valid.all(1)
    good=valid[:,1]
    delta,truth=segments(x),segments(y)
    moving=(truth.norm(dim=-1)>.25)&valid
    stable=moving & (delta.norm(dim=-1)>.05)
    turn=moving[:,1:] & moving[:,:-1]
    def angle(t):
        return torch.atan2(t[...,1],t[...,0])
    diff=angle(delta)-angle(truth)
    theta=torch.atan2(diff.sin(),diff.cos()).abs().rad2deg()
    err=(x-y).norm(dim=-1)
    cerror=(curvature(delta)-curvature(truth)).abs()
    dy=y[good,1,1]-x[good,1,1]
    def avg(t):
        return round(t.mean().item(),6) if t.numel() else None
    launch=(speed<.45)&good&(y[:,1,0]>=.5)
    stop=(speed<.45)&good&(y[:,1,0].abs()<.1)
    blocked=(x[:,1,0]<.35)|~(x[...,0]>.65).any(1)
    return dict(n=len(x),full=int(full.sum()),ade=avg(err[full]),fde=avg(err[full,-1]),
            one=avg(err[good,1]),lat1=avg(dy.abs()),bias=avg(dy),
            p95=float(dy.abs().quantile(.95)) if dy.numel() else None,
            speed=avg(2*(delta[...,0]-truth[...,0]).abs()[valid]),
            lateral=avg((x[...,1]-y[...,1]).abs()[valid]),
            heading=avg(theta[stable]),head_missing=int((moving&~stable).sum()),moving=int(moving.sum()),
            curvature=avg(cerror[turn]),launch=int(launch.sum()),miss=int((launch&blocked).sum()),
            stop=int(stop.sum()),creep=int((stop&~blocked).sum()),
            loss={k:float(z) for k,z in loss_terms(x,y,valid).items()})


def score(packs):
    combined={k:torch.from_numpy(np.concatenate([p[k] for p in packs])) for k in packs[0]}
    y,v,s=(combined[k] for k in ('y','valid','speed'))
    cv=torch.zeros_like(y)
    cv[...,0]=s[:,None]*torch.arange(1,7)[None,:]*.5
    return {k:metrics(combined[k] if k!='cv' else cv,y,v,s) for k in [*MODELS,'cv']}


def paired(nets,c,spans,device):
    outputs=[]
    for start,end in spans:
        states=dict.fromkeys(nets)
        for k in range(start,end,WINDOW):
            raw,y,v=burst(c,k,min(end-k,WINDOW))
            batch=dict(y=y,valid=v,speed=torch.tensor([float(f.ego[0])*12 for f in raw[0]],dtype=torch.float32),
                       frames=torch.tensor([f.frame for f in raw[0]]))
            for key,model in nets.items():
                with torch.autocast(device,dtype=torch.bfloat16):
                    o=model(raw,states[key])
                assert o['available'].all()
                states[key]=o['state']
                batch[key]=o['xy'].float().cpu()
                assert torch.isfinite(batch[key]).all()
                del o
            outputs.append(batch)
    return {k:torch.cat([p[k] for p in outputs]).numpy() for k in outputs[0]}


def part(pack,s):
    return {key:val[s] for key,val in pack.items()}


@torch.inference_mode()
def evaluate(device):
    torch.set_num_threads(4)
    out=OUT/'offline'
    out.mkdir(exist_ok=True)
    cp={k:hashlib.sha256((p/'model.pt').read_bytes()).hexdigest() for k,p in MODELS.items()}
    if (out/'weights.json').exists():
        assert cp==read(out/'weights.json')
    atomic(out/'weights.json',cp)
    nets={k:network(device,path=p/'model.pt').eval() for k,p in MODELS.items()}
    res=dict(device=device,weights=cp,progress=0,frames=0,groups={},routes={},complete=False)
    start=time.monotonic()
    bins={}
    def add(group,p):
        bins.setdefault(group,[]).append(p)
    def collect(group,c,spans):
        key=group+'-'+c.e['tag']
        path=out/(key+'.npz')
        if path.exists():
            with np.load(path) as z:
                p=dict(z)
        else:
            p=paired(nets,c,spans,device)
            tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,**p)
            tmp.replace(path)
        ix=np.concatenate([np.arange(a,b) for a,b in spans])
        np.testing.assert_array_equal(p['frames'],[c.steps[i].frame for i in ix])
        np.testing.assert_array_equal(p['y'],c.labels[ix])
        np.testing.assert_array_equal(p['valid'],c.valid[ix])
        add(group,p)
        if group=='dev':
            res['frames']+=len(ix)
            res['progress']+=1
            res['routes'][c.e['tag']]=score([p])
            if res['progress']%5==0 or res['progress']==43:
                res['groups']['dev']=score(bins['dev'])
        res['latest']=key
        res['elapsed_s']=time.monotonic()-start
        atomic(WEB/'eval.json',res)
        print(key,len(ix),res['progress'],round(res['elapsed_s'],1))
        return p
    for group,clips,n in [('old',starts('rgb','hold'),36),('long',bends('rgb','hold'),N),('new',fresh('hold'),N)]:
        for c in clips:
            p=collect(group,c,[(0,n)])
            if group=='old':
                new_start=c.stats['variant']=='launch'
                add('launch' if new_start else 'recover',part(p,slice(6 if new_start else 16)))
            if group=='long':
                if c.stats['kind']=='ordinary':
                    add('ordinary',p)
                else:
                    add('late',part(p,slice(60,None)))
            if group=='new':
                add(c.stats['kind'],p)
                add('initial_'+c.stats['variant'],part(p,slice(24)))
                add('steady',part(p,slice(60,None)))
        res['groups']={name:score(val) for name,val in bins.items()}
        atomic(WEB/'eval.json',res)
    with np.load(OLD/'packets.npz') as packets:
        for c in examples('dev',packets):
            i,j=windows(c)[:2]
            collect('window',c,[(i,i+3),(j,j+3)])
            collect('dev',c,[(0,len(c.steps))])
    assert res['progress']==43 and res['frames']==9598
    res['groups']={name:score(val) for name,val in bins.items()}
    assert res['groups']['window']['v156']['n']==258
    res['complete']=True
    atomic(WEB/'eval.json',res)
    print('complete',res['groups']['dev']['v156'])
