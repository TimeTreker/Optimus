"""CPU checks for real V1.7 schedules, restart, metrics and gradient reduction."""
import json
from types import SimpleNamespace
import cv2
import numpy as np
import torch
from acs_native import Snapshot
from acs_v17 import (optimizer, schedule, Memories, finish, attach_packet,
                     RATES, route, windows, weights)
from acs_v17_review import reference, paired, angles, heading, Counter
from acs_v16 import inputs
from acs_shards import grouped_order, validate
from acs_staged import protocol, WEB, read, save
from acs_v12_labels import Stream
from test_acs_v16_full import packet
from multiprocessing import get_context


def checks():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    inputs()
    m,ref=protocol()
    ix=validate(m,read(WEB/'groups-10k.json'))
    jobs,groups=grouped_order(m,ix,1)
    groups=groups[:4]
    count=sum(g['clips'] for g in groups)
    assert count==163
    jobs=jobs[:count]
    with get_context('fork').Pool(8) as pool:
        counts=pool.map(packet,jobs+m['dev'])
    torch.set_num_threads(6)
    rows=[]
    for g in groups:
        part=jobs[:g['clips']]
        jobs=jobs[g['clips']:]
        plan=schedule(part,ix['seed']+g['id'])
        assert plan==schedule(part,ix['seed']+g['id'])
        original=list(windows(part,1,0,0))
        assert sorted(x for pair in plan for x in pair)==original
        seen={}
        for pair in plan:
            assert len({route(e) for k,e,_,a,b in pair})==2
            for k,e,_,a,b in pair:
                assert seen.get(k,0)==a and a<b<=a+10
                seen[k]=b
        assert sum(seen.values())==10000
        rows.append(dict(group=g['id'],windows=2*len(plan),pairs=len(plan),clips=len(part),
                         final=[x[1]['tag'] for x in plan[-1]]))
        print('SCHEDULE',rows[-1])
    assert not jobs
    clips=[SimpleNamespace(e=dict(sha=k,n=30),resets={0,20}) for k in ('a','b')]
    bank=Memories('cpu')
    for i,clip in enumerate(clips):
        assert bank.before(clip,0) is None
        bank.after(clip,10,Snapshot(torch.tensor(float(i),requires_grad=True),
                        torch.tensor([i]),(0.,0.,0.),i,i))
    bank=Memories('cpu',bank.save())
    for i in (1,0):
        clip=clips[i]
        state=bank.before(clip,10)
        assert state.value.item()==i and not state.value.requires_grad
        bank.after(clip,20,state)
        assert bank.before(clip,20) is None
        bank.after(clip,30,None)
    assert not bank.items
    a=torch.nn.Linear(2,1,bias=False)
    b=torch.nn.Linear(2,1,bias=False)
    b.load_state_dict(a.state_dict())
    x=torch.tensor([[30.,0.],[-27.,2.]])
    for u in x:
        a(u).sum().backward()
    b(x).mean().backward()
    opt=torch.optim.SGD(a.parameters(),lr=.1)
    assert finish(a,opt,2)>1
    torch.nn.utils.clip_grad_norm_(b.parameters(),1.)
    torch.optim.SGD(b.parameters(),lr=.1).step()
    torch.testing.assert_close(a.weight,b.weight)
    assert finish(a,opt,0) is None
    xy=lambda phi:np.array([[[0,0],[np.cos(np.radians(phi)),np.sin(np.radians(phi))]]])
    c=Counter()
    angles(c,xy(-179),xy(179))
    assert abs(heading(c)['fixed']['bias']-2)<1.e-6
    angles(c,xy(180),xy(0))
    assert abs(heading(c)['fixed']['mae']-91)<1.e-6
    assert heading(c)['matched']['mae'] is None
    assert 'link' in weights() and 'plan' not in weights()
    net,_=reference(4,'cpu')
    opt=optimizer(net,'cpu')
    assert {g['name']:g['lr'] for g in opt.param_groups}==RATES
    for prefix in ('query','curve','endpoints','length','bearing','sampling','logdev'):
        assert all(any(p is w for w in opt.param_groups[-1]['params'])
                   for p in getattr(net.lanes,prefix).parameters())
    entry=part[0]
    clip=Stream(entry,1)
    for a in (0,10):
        raw=clip.window(a,a+10,True)[0]
        attach_packet(entry,raw)
        assert raw[0][0].reset==(a==0)
    base,_=reference(3,'cpu')
    left,right=paired(base,net,m['dev'],ix,4,lambda *a,**k:None,lambda:None,'cpu',3)
    print('PROBE',left['direction'],right['direction'])
    assert left['direction']['fixed']['n']==right['lanes']>0
    assert left['direction']['fixed']['mae']!=right['direction']['fixed']['mae']
    save(WEB/'checks.json',dict(train=40000,clips=count,groups=rows,train_packets=sum(counts[:count]),
          dev_packets=sum(counts[count:]),rates=RATES,locked=m['locked'],manifest=ix['manifest']))
    print('PASS schedules, memory, restart, accumulation, heading, real comparison')


if __name__=='__main__':
    checks()
