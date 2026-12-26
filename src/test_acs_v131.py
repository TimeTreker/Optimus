"""CPU contract tests and disposable real-data update."""
import torch
from types import SimpleNamespace as NS
from acs_v113 import LocalRead,arrivals,N
from joint_acs_v131 import setup,optimizer,split_check,channels,SEED,digest
from acs_v113_loss import supervise,WEIGHTS
from acs_v17 import attach_packet
from acs_v12_labels import Stream
from train_acs_native import magnitude,amp
from train_acs_v110 import plans,ROOT,WEB,save


def audit(net):
    modules=dict(visual=net.net.visual,point=net.net.lidar.point,writer=net.net.writer,
                 detail=net.net.detail,fusion=net.net.fusion,local=net.local,evidence=net.net.evidence,
                 refine=net.refine,depth=net.net.depth,**net.heads)
    modules.update({f'kv{i}':m for i,m in enumerate(net.local.kv)})
    d={k:magnitude(m) for k,m in modules.items()}
    missing=[k for k,p in net.named_parameters() if p.requires_grad and p.grad is None]
    blocks=[magnitude(m) for m in net.net.visual.blocks]
    print('GRAD',d,'blocks',blocks,'unreached',missing,flush=True)
    assert not any(p.grad is not None for p in net.net.lanes.parameters())
    return dict(grads=d,blocks=blocks,missing=missing)


def contracts():
    local=LocalRead()
    x=torch.randn(1,N,128)
    live=torch.ones(1,N,dtype=torch.bool)
    src=[(torch.randn(1,N,k),~live) for k in [96,140,128]]
    y,w=local(x,live,*src)
    assert torch.equal(y,x) and not w.any()
    src[0][1][0,0]=True
    y,w=local(x,live,*src)
    assert torch.equal(x[:,4:100],y[:,4:100]) and (w[:3]>0).all() and not w[3:].any()
    assert abs(float(w.sum().detach())-16)<.01
    assert torch.equal(local(x,~live,*src)[0],x)
    f=NS(deadline=1000,writes=[NS(published=1001,cutoff=999,items=[NS(cap=980,source=0)]),
           NS(published=1000,cutoff=990,items=[NS(cap=993,source=2),NS(cap=985,source=1)])])
    assert [e.source for e in arrivals(f)]==[1]


def test():
    torch.set_num_threads(12)
    contracts()
    m,ix,groups,seq=plans()
    split=split_check(m,ix,groups)
    e=next(t[1] for group in seq for pair in group for t in pair if t[1]['tag']=='scale-608')
    print('contracts OK',e['tag'])
    clip=Stream(e,0,hold=-1,drop=False)
    net=setup('cpu')
    opt=optimizer(net,'cpu')
    raw,_,_,_,labels=clip.window(60,63,True)
    attach_packet(e,raw)
    with amp('cpu'):
        out=net(raw)
        loss,terms,counts=supervise(e,raw,out,labels)
    print('forward',float(loss.detach()),counts,out['support'])
    assert set(WEIGHTS)==set(terms) and torch.isfinite(loss)
    loss.backward()
    info=audit(net)
    info['grads'].update(channels(net))
    assert not info['missing']
    before={k:p.detach().clone() for k,p in net.named_parameters() if p.requires_grad}
    assert all(x>0 for x in info['grads'].values()) and min(info['blocks'])>0
    params=sum(p.numel() for p in net.parameters() if p.requires_grad)
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    delta={k:float((p.detach()-before[k]).float().norm()) for k,p in net.named_parameters() if p.requires_grad}
    for prefix in ['net.visual.','net.lidar.point.','net.writer.','net.fusion.','net.chart.','net.depth.','local.']+['heads.'+name+'.' for name in net.heads]:
        assert any(v>0 for k,v in delta.items() if k.startswith(prefix)),prefix
    info.update(split=split,seed=digest(SEED.read_bytes()),updated_tensors=sum(v>0 for v in delta.values()))
    print('PASS',params,float(norm))
    save(WEB/'tested.json',dict(info,params=params,loss=float(loss.detach()),counts=counts,
                                 frames=len(raw[0]),tag=e['tag'],norm=float(norm)))


if __name__=='__main__':
    test()
