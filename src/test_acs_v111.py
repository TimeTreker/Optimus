"""Check the fixed baseline, geometry, selection, gradients and disclosure counts."""
import numpy as np
import torch
from acs_v111 import relief,setup,losses
from acs_v111_review import continuity
from train_acs_v111 import plans,source,WEB,ROOT,BASE,read,save,augment,amp,attach_packet
from acs_v12_labels import Stream


def test():
    torch.set_num_threads(5)
    m,ix,groups,seq=plans()
    assert sum(map(len,seq))==2033 and len(set(t for g in groups for t in g['tags']))==163
    assert m['locked']==6 and sum(g['frames'] for g in groups)==40000
    assert read(WEB/'attribution.json')['clips']['dev-212']['bad']==196
    assert read('/v110/web/groups-10k.json')==ix
    geo=torch.zeros(2,20000,12)
    geo[0,:,0]=1.
    geo[0,:,1]=1.2
    geo[0,:,2:4]=.12
    a=4510
    geo[0,a,2:4]=.72
    metric,allowed,flat=relief(geo)
    assert not allowed[1].any() and not flat[1].any() and flat[0,6500]
    assert allowed[0,a] and abs(float(metric[0,a,0])-.6)<.001
    mask=np.zeros((200,100),bool)
    mask[30:60,30:55]=True
    f=mask.flatten()
    assert continuity(np.ones_like(f),f,f,f)['long']==0
    assert continuity(np.ones_like(f),f,f,~np.ones_like(f))['long']>0
    print('schedule + relief + contour checks passed',flush=True)
    if not (WEB/'reference.json').exists():augment(BASE,old=True)
    e=next(d for d in m['dev'] if d['tag']==ix['quick'][0])
    clip=Stream(e,0)
    raw,_,_,_,labels=clip.window(0,3,False)
    attach_packet(e,raw)
    net,head=setup('cpu')
    with torch.no_grad(),amp('cpu'):base=net(raw)
    with amp('cpu'):
        pred=head(base)
        loss,terms,stats=losses(pred,labels,base['available'])
    loss.backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in head.parameters())
    assert all(t.grad is None for t in net.parameters())
    assert torch.equal(pred['chart'][...,[0,2]],base['chart'][...,[0,2]])
    assert (pred['edge']>=base['chart'][...,1]).all()
    assert (pred['surface'][...,2]>=base['surface'][...,2]).all()
    assert torch.equal(pred['surface'][~pred['allowed']],base['surface'][~pred['allowed']])
    assert torch.isfinite(loss)
    print('PASS',float(loss.detach()),read(WEB/'reference.json')['scores']['overall'],flush=True)
    save(ROOT/'tested.json',source())


if __name__=='__main__':test()
