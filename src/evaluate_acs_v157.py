"""Chronological model comparison, cached under immutable checkpoint digests."""
import sys,time,hashlib
from pathlib import Path
import numpy as np
import torch
from data_acs_v157 import OUT,WEB,BASE,traffic,archived,legacy,fresh,read
from evaluate_acs_v156 import metrics,paired
from train_acs_v153 import network,atomic

KEYS=(*BASE,'v157','cv')


def masks(p):
    v=p['speed']
    ok=p['valid'][:,1]
    f=p['y'][:,1,0]
    waiting=(v<.45)&ok
    return dict(stop=waiting&(abs(f)<.10),
                launch=waiting&(f>=.50),
                low=(v>=.45)&(v<2)&ok,
                decel=(v>=.45)&(v-f>.30)&ok)


def score(parts):
    data={k:np.concatenate([d[k] for d in parts]) for k in parts[0]}
    x={k:torch.from_numpy(t) for k,t in data.items()}
    cv=torch.zeros_like(x['y'])
    cv[...,0]=x['speed'][:,None]*torch.arange(1,7)[None,:]*.5
    x['cv']=cv
    ret={}
    for key in KEYS:
        m=metrics(x[key],x['y'],x['valid'],x['speed'])
        shift=x[key][:,1,0]-x['speed']
        hit=x['valid'][:,1]&(x['speed']<.45)&(x['y'][:,1,0]>=.5)
        m['weak']=int((hit&(shift<=.45)).sum())
        m['long1']=float((x[key][:,1,0]-x['y'][:,1,0]).abs()[x['valid'][:,1]].mean())
        m['bias_x']=float((x[key][:,1,0]-x['y'][:,1,0])[x['valid'][:,1]].mean())
        ret[key]=m
    return ret


def compare(parts):
    scores={}
    for name,values in parts.items():
        if values:
            scores[name]=score(values)
    return scores


def source_clips(number):
    if number:
        yield from (('regular',c) for c in archived('tune'))
        if number>1:
            yield from (('traffic',c) for c in traffic('tune'))
    else:
        yield from (('traffic',c) for c in traffic('hold'))
        yield from (('bend',c) for c in fresh('hold'))
        yield from (('dev',c) for c in legacy('dev'))


def subgroups(bins,p,group,c):
    def add(k,d):
        bins.setdefault(k,[]).append(d)
    add(group,p)
    if group!='traffic':return
    add(c.stats['variant'],p)
    masks2=masks(p)
    if c.stats['variant']=='queue':
        masks2.update(follow=masks2['low'],resume=masks2['launch'],
                      steady_stop=masks2['stop']&(np.arange(len(p['speed']))>=10))
    else:
        masks2.update(open_launch=masks2['launch'])
    for key,idx in masks2.items():
        if idx.any():
            add(key,{k:v[idx] for k,v in p.items()})


def use_previous(group,c,n,sha):
    prior=Path('/out56/offline')
    if group not in ('bend','dev'):return {}
    assert all(read(prior/'weights.json')[k]==sha[k] for k in BASE)
    group='new' if group=='bend' else group
    with np.load(prior/(group+'-'+c.e['tag']+'.npz')) as z:
        np.testing.assert_array_equal(z['frames'],[f.frame for f in c.steps[:n]])
        np.testing.assert_array_equal(z['y'],c.labels[:n])
        np.testing.assert_array_equal(z['valid'],c.valid[:n])
        np.testing.assert_allclose(z['speed'],[float(f.ego[0])*12 for f in c.steps[:n]],atol=1.e-5)
        return {k:z[k] for k in BASE}


def on_disk(dest,model,c,n,device):
    if not dest.is_file():
        p=paired({'prediction':model},c,[(0,n)],device)
        tmp=dest.with_suffix('.partial.npz')
        np.savez(tmp,**p)
        tmp.replace(dest)
    with np.load(dest) as z:
        data=dict(z)
    np.testing.assert_array_equal(data['frames'],[f.frame for f in c.steps[:n]])
    np.testing.assert_array_equal(data['y'],c.labels[:n])
    np.testing.assert_array_equal(data['valid'],c.valid[:n])
    return data


@torch.inference_mode()
def evaluate(device,number):
    # Never use CPU packets as identical to cached CUDA inference.
    if device=='cpu':torch.set_num_threads(12)
    assert number or device=='cuda'
    paths=dict(BASE,v157=OUT/('round-%02d.pt'%number if number else 'model.pt'))
    hashes={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()}
    models={k:network(device,path=f).eval() for k,f in paths.items()}
    path=WEB/('tune-%02d.json'%number if number else 'eval.json')
    dest=OUT/('offline' if device=='cuda' else 'offline-cpu')
    dest.mkdir(exist_ok=True)
    start=time.monotonic()
    meta=dict(complete=False,epoch=number,weights=hashes,frames=0,progress=0,total=0,groups={},routes={},device=device)
    bins={}
    for group,c in source_clips(number):
        if device=='cpu' and (OUT/'request-eval-cuda').exists():
            print('calibration handoff',number)
            return
        key=group+'-'+c.e['tag']
        n=len(c.steps) if group!='bend' else 126
        data=use_previous(group,c,n,hashes)
        for k,model in models.items():
            if k in data:continue
            if device=='cpu' and (OUT/'request-eval-cuda').exists():
                print('calibration handoff',number)
                return
            cache=dest/(key+'-'+hashes[k]+'.npz')
            item=on_disk(cache,model,c,n,device)
            data[k]=item.pop('prediction')
            for col,a in item.items():
                if col in data:np.testing.assert_array_equal(data[col],a)
                else:data[col]=a
        subgroups(bins,data,group,c)
        if group=='dev':
            meta['frames']+=n
            meta['progress']+=1
        meta['total']+=n
        meta['routes'][key]=score([data])
        if not number and group=='traffic':
            out=dest/(key+'.npz')
            np.savez(out,**data)
        if group!='dev' or meta['progress']%5==0:
            meta['groups']=compare(bins)
        meta['elapsed_s']=time.monotonic()-start
        meta['latest']=key
        print('eval',number,key,meta['total'],round(meta['elapsed_s'],2))
        atomic(path,meta)
    if not number:
        assert meta['progress']==43 and meta['frames']==9598
    meta['groups']=compare(bins)
    meta['complete']=True
    atomic(path,meta)
    print('done',number,meta['total'],meta['groups']['regular' if number else 'dev']['v157'])
