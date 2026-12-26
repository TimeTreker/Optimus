"""Smoke, causality, missing packet and independent-gradient tests."""
import torch,numpy as np
from types import SimpleNamespace as Obj
from prepare_acs_v130 import CACHE,read,save,WEB,cache,History,ROOT,Stream
from acs_v130 import Independent,decide,K,DIM,LR
from train_acs_v130 import update,load


def test():
    torch.set_num_threads(3)
    m=read(CACHE/'mini.json')
    clips=read(ROOT/'manifest.json')['train']
    net=Independent()
    control=Independent()
    opt=torch.optim.AdamW(net.parameters(),lr=LR)
    inputs=[];late_reads=0
    for tag,info in m['items'].items():
        if info['group']:
            ids,tensors=load(tag,info,'cpu')
            inputs.append([a[:ids[20]] for a in tensors])
            continue
        block=cache(info)
        e=next(e for e in clips if e['tag']==tag)
        src=Stream(e,0,hold=-1,drop=False)
        memory=History(e['folder'],src.files)
        opened=[]
        def spy(i):
            opened.append(i)
            return History.open_scan(memory,i)
        memory.open_scan=spy
        for f in src.steps:
            lag=memory.ingest(f)
            if lag:
                k,x=memory.query(f)
                a,b=block['offsets'][f.index:f.index+2]
                assert np.array_equal(k,block['key'][a:b]) and np.array_equal(x.astype('f2'),block['x'][a:b])
                assert all(idx<f.index for idx in opened)
                if len(k):late_reads+=1
            if late_reads>=5:break
        assert late_reads==5
        memory.ingest(src.steps[0])
        assert len(memory.query(src.steps[0])[0])==0
    # Equal capture poses. Late event cannot contribute before publication.
    ev=Obj(index=0,source=4,cap=0,pose=(0.,0.,0.))
    w=Obj(items=[ev],cutoff=105000,published=110000)
    f=Obj(index=1,cap=100000,reset=True,writes=[w],deadline=109999,pose=ev.pose,ego=(0.,0.))
    mem=History('',[])
    assert mem.ingest(f) and not mem.scans
    f.deadline=110000
    assert mem.ingest(f) and list(mem.scans)==[0]
    assert len(inputs)==2
    x=max((item[0] for item in inputs),key=len)
    assert len(x)>0
    assert x.shape[1]==DIM
    a=net(x)
    changed=x.clone()
    changed[:,50:62]=1-changed[:,50:62]
    b=net(changed)
    assert torch.equal(a[:4],b[:4]) and not torch.equal(a[4:],b[4:])
    only=net(x)[2].sum()
    only.backward()
    assert all((p.grad[:2]==0).all() and (p.grad[3:]==0).all() for p in net.params)
    loss=update(net,opt,inputs)
    assert np.isfinite(loss).all()
    assert all(any(not torch.equal(p[i],q[i]) for p,q in zip(net.params,control.params)) for i in range(K))
    base=np.arange(20000,dtype='u1')&31
    choices=decide(base,np.arange(len(x)),x.numpy(),a.detach().sigmoid().numpy())
    assert choices.shape==(K,len(x))
    assert (choices[:,(base[:len(x)]&3)==2]==2).all()
    assert not ((choices==1)&((base[:len(x)]&3)!=1)).any()
    result=dict(passed=True,loss=loss.tolist(),versions=K,train_frames=40,late_reads=late_reads,causal=True)
    save(WEB/'paired-test.json',result)
    print(result)


if __name__=='__main__':test()
