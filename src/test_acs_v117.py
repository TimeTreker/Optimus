"""Causality, label isolation, numerics, correction invariants and a two-clip step."""
import numpy as np
import torch
from train_acs_v117 import append_labels
from acs_v117 import Pair,loss,combine,probabilities
from prepare_acs_v116 import CACHE,evidence,Stream,Returns,read,WEB,save,ROOT,digest
from acs_v111_review import decode
from pathlib import Path


def test():
    torch.set_num_threads(3)
    mini=read(CACHE/'mini.json')
    m=read(ROOT/'manifest.json')
    parts=[]
    net=Pair()
    for tag,z in mini['items'].items():
        assert digest((CACHE/(tag+'.npz')).read_bytes())==z['digest']
        with np.load(CACHE/(tag+'.npz'),allow_pickle=False) as a:
            if z['group']:
                end=a['offsets'][10]
                y=append_labels(tag,z['sha'],a)
                parts.append([torch.from_numpy(a['x'][:end]).float(),torch.from_numpy(y[:end]).float()])
                continue
            assert 'y' not in a.files and tag=='dev-772'
            src=Stream(next(e for e in m['dev'] if e['tag']==tag),0,hold=-1,drop=False)
            mem=Returns()
            for f in src.steps[:24]:
                j=f.index
                left,right=a['offsets'][j:j+2]
                k,x=evidence(src,f,mem)
                assert np.array_equal(k,a['key'][left:right]) and np.array_equal(x.astype('f2'),a['x'][left:right])
                if len(x):
                    baseline=read(Path('/v116/web/protected/g4')/tag/(str(j)+'.json'))
                    old=decode(baseline['masks']['trial'])
                    h=decode(baseline['heights']['trial'])
                    estimate=probabilities(net,torch.tensor(x))[0]
                    v=combine(decode(baseline['masks']['frozen'])&31,decode(baseline['masks']['previous'])&31,old&31,k,x,estimate)
                    assert not ((v^old)&8).any()
                    assert not ((v^old)&(4|16)).any()
                    assert not (((v&3)==1)&((old&3)!=1)).any()
                    assert np.array_equal(v[~np.isin(np.arange(len(v)),k)]&3,(old[~np.isin(np.arange(len(v)),k)]&3))
            assert len(mem.scans)<=4 and all(i[0]<=f.cap for i in mem.scans)
            first=next(f for f in src.steps if f.reset)
            _,x=evidence(src,first,mem)
            assert not x[:,14:18].any()
    assert len(parts)==2
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    total=[]
    for x,y in parts:
        assert len(x) and x[:,14].max()>0
        a,b=net(x)
        other=x.clone()
        other[:,14:18]=0
        assert torch.equal(a,b) and not torch.equal(a,net(other)[0])
        first,_=loss(y,a); second,_=loss(y,b,False)
        ((first+second)/2).backward()
        total.append(first.item())
    assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.norm()>0 for p in net.parameters())
    assert not set(net.temporal.parameters())&set(net.control.parameters())
    grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
    opt.step()
    assert not all(torch.equal(a,b) for a,b in zip(net.temporal.parameters(),net.control.parameters()))
    # Translating ego one cell puts a measurement from x=.6 at x=.2.
    from types import SimpleNamespace
    from unittest.mock import patch
    xyz=np.array([[.2,.2,0.]])
    m=Returns()
    field=np.zeros(20000,'u1');field[5150]=4
    m.scans=[(1,(0.,0.,0.),field)];m.last=(0,1)
    f=SimpleNamespace(index=1,cap=100001,pose=(.4,0.,0.),reset=False)
    with patch('returns_acs_v116.current_scan',return_value=True),patch('returns_acs_v116.delivered',return_value=xyz):
        k,x=m.read(f,None)
        assert k[0]==5050 and x[0,15]==1 and x[0,17]==1
        f.index=4
        k,x=m.read(f,None)
        assert x[0,14]==0
    report=dict(train_frames=20,dev_frames=24,grad=grad,loss=total,causal=True,disjoint=True,
        protected_discount=mini['counts']['protected_discount'],params=sum(p.numel() for p in net.temporal.parameters()))
    save(WEB/'paired-test.json',report)
    print('TEST',report)


if __name__=='__main__':test()
