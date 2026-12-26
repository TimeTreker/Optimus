"""Stress-test the effect of consecutive updates with near-identical labels.
Weights are isolated and discarded. Only geometry supervision on train windows.
"""
from pathlib import Path
from copy import deepcopy
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from acs_staged import amp, ROOT
from acs_v16 import load_model
from acs_v16_loss import weights
from swap_acs_v16_drop import measure

OUT=Path('/audit')


def read(path):
    for _ in range(360):
        if path.exists():
            break
        time.sleep(1)
    return torch.load(path,weights_only=True,map_location='cpu')


def loss(head,clip):
    tile=clip['tile']
    labels=clip['labels']
    slot=labels['slot']
    mask=labels['mask']
    target=labels['centers']
    assert not labels['links'][:,1].any()
    g=head.geometry(tile,slot)
    distance=F.smooth_l1_loss(g['xy'],target,reduction='none',beta=.4).mean(-1)
    dev=g['dev']
    geom=(.5*distance+.5*(distance*(-dev).exp()+dev)).mean(-1)
    arc=target.diff(dim=2).norm(dim=-1).sum(-1)
    near=((arc-g['span']).abs()<=1.6).float()
    length=F.smooth_l1_loss(g['length'],arc,beta=1.,reduction='none')/4
    length=length+.6*F.binary_cross_entropy_with_logits(g['gate'],near,reduction='none')
    ends=F.smooth_l1_loss(g['ends'],target[:,:,[0,-1]],beta=.4,reduction='none').mean((-1,-2))
    w=weights()
    return (w['geometry']*geom+w['endpoint']*ends+w['length']*length)[mask].mean()


@torch.no_grad()
def eval_dev(head,test):
    out={}
    for tag,(tile,score,y) in test.items():
        v=measure(head,tile,score,y)
        out[tag]={k:v[k] for k in ['lanes','proposals','matches','half','angle','start_lat','end_lat','err','lateral']}
    return out


def trial(base,data,test,order,lr,scope='full'):
    head=deepcopy(base)
    names=['query','length','endpoints','curve','logdev'] if scope=='full' else [scope]
    for name,p in head.named_parameters():
        p.requires_grad_(name.split('.')[0] in names)
    params=[p for p in head.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=.01)
    result={}
    pos={'A':0,'B':0}
    for n,k in enumerate(order,1):
        sample=data[k][pos[k]%3]
        pos[k]+=1
        opt.zero_grad(set_to_none=True)
        value=loss(head,sample)
        value.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if n in (3,6,10,15,18,20):
            result[n]=dict(train_loss=float(value.detach()),norm=float(norm),dev=eval_dev(head,test))
    return result


def main():
    torch.set_num_threads(2)
    net,_,n=load_model(ROOT/'groups/group-003.pt',True)
    assert n==30000
    test={}
    for tag in ('dev-691','dev-26','dev-119','dev-212'):
        batch=read(OUT/f'{tag}-g3.pt')
        with torch.no_grad(),amp('cpu'):
            tile,score=net.lanes(batch['hidden'])
        test[tag]=tile,score,batch['labels']
    initial=eval_dev(net.lanes,test)
    print('BASE',initial,flush=True)
    d={k:[read(OUT/f'{name}-{i}.pt') for i in (1,2,3)] for k,name in [('A','expert-348'),('B','expert-5')]}
    assert all(v['tag'].startswith('expert-') for group in d.values() for v in group)
    results={'base':initial,'trials':{}}
    for key,order,lr,scope in [
        ('A','A'*20,4e-4,'full'),('B','B'*20,4e-4,'full'),
        ('A_then_B','A'*10+'B'*10,4e-4,'full'),
        ('B_then_A','B'*10+'A'*10,4e-4,'full'),
        ('alternate','AB'*10,4e-4,'full'),
        ('B_quarter','B'*20,1e-4,'full'),
        ('B_endpoints','B'*20,4e-4,'endpoints'),
        ('B_query','B'*20,4e-4,'query')]:
        t=trial(net.lanes,d,test,order,lr,scope)
        results['trials'][key]=dict(order=order,lr=lr,scope=scope,results=t)
        print(key,[(i,round(row['dev']['dev-691']['angle'],2),sum(v['half'] for v in row['dev'].values())) for i,row in t.items()],flush=True)
        dest=OUT/'stress.json'
        dest.with_suffix('.tmp').write_text(json.dumps(results,allow_nan=False))
        dest.with_suffix('.tmp').replace(dest)


if __name__=='__main__':
    main()
