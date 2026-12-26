"""CPU checks for real V1.9 schedules, restart, metrics and gradient reduction."""
import json
from types import SimpleNamespace
import cv2
import numpy as np
import torch
from acs_native import Snapshot
from acs_v17 import schedule, Memories, finish, attach_packet, route, windows
from acs_v19 import optimizer, RATES, weights, install, Tape, extra_loss, rotate, motion_pairs
from acs_v18 import suppress, losses, pad
from acs_v18_review import angles, heading, Counter
from acs_v19_review import reference as make_ref,paired
from acs_v18_review import reference
from acs_v16 import inputs
from acs_shards import grouped_order, validate
from acs_staged import protocol, WEB, read, save
from acs_v12_labels import Stream
from test_acs_v16_full import packet
from multiprocessing import get_context


def check_release():
    from review_acs_v18_nms import narrow
    xy=torch.stack([torch.linspace(1,20,12),torch.zeros(12)],1)
    lines=torch.stack([xy,xy+torch.tensor([0.,.15]),xy.flip(0),xy+torch.tensor([0.,.8]),xy+torch.tensor([0.,3.]),xy+torch.tensor([0.,2.])*torch.linspace(0,1,12)[:,None]])
    confidence=torch.tensor([.9,.8,.7,.6,.5,.4])
    assert narrow(lines,confidence)==[1]
    assert suppress(lines,confidence)==[1,3]
    from review_acs_v18_nms import conservative
    model=SimpleNamespace(lanes=SimpleNamespace())
    base=torch.logit(torch.tensor([[.36,.29,.36,.29]]))
    cur=base-.18
    model.lanes.publish=lambda tile:base
    model.lanes.proposals=lambda tile,raw:(cur.clone(),None)
    lines=torch.stack([torch.stack([torch.linspace(0,n,12),torch.ones(12)*j*5.],1) for j,n in enumerate([4.,5.,13.,15.])])
    model.lanes.refine=lambda tile,idx:(None,{'xy':lines[None]})
    model.lanes.geometry=lambda tile,idx:{'xy':lines[idx]}
    tile=torch.zeros(1,1,80)+4
    x=dict(tile=tile)
    a=conservative(model,x)['score']
    b=conservative(model,x,True)['score']
    c=conservative(model,x,floor_only=True)['score']
    torch.testing.assert_close(a,cur)
    torch.testing.assert_close(c[:,:2],base[:,:2])
    torch.testing.assert_close(c[:,2:],cur[:,2:])
    assert int((c.sigmoid()>=.35).sum())==1 and int((b.sigmoid()>=.35).sum())==2
    print('PASS original short score floor, long lane unchanged, no bonus')


def check_temporal():
    lane=torch.stack([torch.linspace(0,5,12),torch.zeros(12)],1)[None]
    turned=rotate(lane,torch.tensor([.08]))
    torch.testing.assert_close(lane.mean(1),turned.mean(1))
    torch.testing.assert_close(lane.diff(dim=1).norm(dim=-1),turned.diff(dim=1).norm(dim=-1))
    tape=Tape()
    frame=lambda i:SimpleNamespace(reset=i==0,index=i,cap=100000*i,pose=(i*.2,0.,0.))
    step=lambda i,xy,score:tape.update(frame(i),xy,torch.tensor([score]),torch.tensor([.7]))
    assert step(0,lane,.52)[1].item()==0
    p,n=step(1,lane-torch.tensor([.2,0.]),.34)
    assert .35<p.item()<=.386 and n.item()==1
    p,n=step(2,lane.flip(1),.34)
    assert n.item()==0 and p.item()<.35
    assert step(6,lane,.3)[1].item()==0
    assert step(0,lane,.35)[1].item()==0
    y=torch.stack((lane,lane-torch.tensor([.2,0.])))
    assert motion_pairs(y,torch.ones(2,1,dtype=torch.bool),[frame(0),frame(1)])[1].item()
    assert not motion_pairs(y,torch.ones(2,1,dtype=torch.bool),[frame(0),frame(0)])[1].item()


def checks():
    check_temporal()
    check_release()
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
    net=install(net,'cpu').eval()
    opt=optimizer(net,'cpu')
    assert {g['name']:g['lr'] for g in opt.param_groups}==RATES
    for prefix in ('query','curve','endpoints','length','bearing','sampling','logdev'):
        assert all(any(p is w for w in opt.param_groups[-3]['params'])
                   for p in getattr(net.lanes,prefix).parameters())
    entry=part[0]
    clip=Stream(entry,1)
    for a in (0,10):
        raw=clip.window(a,a+10,True)[0]
        attach_packet(entry,raw)
        assert raw[0][0].reset==(a==0)
    line=torch.stack([torch.linspace(1,19,12),torch.zeros(12)],-1)
    lines=torch.stack([line,line+.15,line.flip(0),line+torch.tensor([0.,3.]),line+torch.tensor([0.,2.])*torch.linspace(0,1,12)[:,None]])
    assert suppress(lines,torch.tensor([.8,.7,.6,.5,.4]))==[1]
    slots,valid=pad(torch.tensor([[True,False,True],[False,False,False]]))
    assert slots.tolist()==[[0,2],[0,0]] and valid.sum()==2
    assert not valid[1].any()
    raw,_,_,_,labels=clip.window(0,2,True)
    attach_packet(entry,raw)
    net.train()
    with torch.no_grad():
        tile=net(raw,None,auxiliary=True)['tile']
    terms,_=losses(net.lanes,tile,labels,torch.ones(len(tile),dtype=torch.bool))
    assert set(terms)=={'rank','fit','shape','turn'}
    sum(terms.values()).backward()
    assert all(p.grad is None for k,p in net.named_parameters() if 'lanes.detail.' not in k)
    assert net.lanes.detail.conf.weight.grad.abs().sum()>0 and net.lanes.detail.delta.weight.grad.abs().sum()>0
    assert len(read(WEB/'audit.json')['cases'])==34
    net.zero_grad(set_to_none=True)
    terms,nums=extra_loss(net.lanes,tile,labels,torch.ones(len(tile),dtype=torch.bool),raw[0])
    assert set(terms)=={'short_axis','order','local_fit','agreement'}
    sum(terms.values()).backward()
    assert net.lanes.stability[-1].weight.grad.norm()>0
    assert all(p.grad is None for k,p in net.named_parameters() if 'lanes.stability.' not in k)
    net.eval()
    base,_=make_ref(4,'cpu')
    left,right=paired(base,net,m['dev'],ix,4,lambda *a,**k:None,lambda:None,'cpu',3)
    print('PROBE',left['direction'],right['direction'])
    assert left['direction']['fixed']['n']==right['lanes']>0
    assert left['direction']['fixed']['mae']!=right['direction']['fixed']['mae']
    save(WEB/'checks.json',dict(train=40000,clips=count,groups=rows,train_packets=sum(counts[:count]),
          dev_packets=sum(counts[count:]),rates=RATES,locked=m['locked'],manifest=ix['manifest']))
    print('PASS schedules, memory, restart, accumulation, heading, real comparison')


if __name__=='__main__':
    checks()
