"""CPU checks: frozen V1.13, timing, local calibration and supervision zones."""
import torch
from acs_v113 import N
from acs_v115 import setup,optimizer
from acs_v115_loss import supervise,WEIGHTS,weights,region,cross
from acs_v17 import attach_packet
from acs_v12_labels import Stream
from train_acs_native import amp,magnitude
from train_acs_v110 import plans,WEB,save


def audit(net):
    assert not net.base.training and all(p.grad is None and not p.requires_grad for p in net.base.parameters())
    grads={k:magnitude(getattr(net.branch,k)) for k in ('context','lift','neighbour','occupancy','edge','height')}
    missing=[k for k,p in net.branch.named_parameters() if p.grad is None]
    print('GRAD',grads,'missing',missing)
    assert not missing
    return dict(grads=grads,missing=missing)


def invariant(out):
    assert torch.equal(out['road'],out['original_chart'][...,0])
    assert torch.equal(out['divider'],out['original_chart'][...,2])
    assert not ((out['label']==1)&(out['original']!=1)).any()
    assert not ((out['label']!=out['original'])&~out['seen']).any()
    assert not (out['reject']&(~out['flat']|out['raised'])).any()
    old=out['original_chart'][...,1]
    assert (out['edge']<=old).all() and not (out['reject']&out['cluster']).any()
    assert torch.equal(cross(old>=0),cross(out['edge']>=0))


def test():
    torch.set_num_threads(10)
    road=torch.zeros(1,N,dtype=torch.bool)
    road[:,5050]=True
    free=torch.zeros_like(road)
    free[:,2020]=True
    main,rim=region(road,free,road,torch.ones_like(road))
    assert main.sum()==2 and rim.sum()==56 and rim[0,5053] and not rim[0,5351]
    from acs_v115 import continuity
    pre=torch.randn(2,N)
    post=continuity(pre,pre-1.4)
    assert torch.equal(cross(pre>=0),cross(post>=0)) and (post<=pre).all()
    assert (post!=pre).any()
    m,ix,groups,seq=plans()
    e=next(t[1] for group in seq for pair in group for t in pair if t[1]['tag']=='scale-608')
    clip=Stream(e,0,hold=-1,drop=False)
    net=setup('cpu')
    opt=optimizer(net,'cpu')
    raw,_,_,_,labels=clip.window(60,63,True)
    attach_packet(e,raw)
    with amp('cpu'):
        out=net(raw)
        loss,terms,counts=supervise(e,raw,out,labels)
        control,_,_=supervise(e,raw,out['uniform'],labels,uniform=True)
        assert torch.equal(out['label'],out['uniform']['label']) and torch.equal(out['occ'],out['uniform']['occ'])
    assert counts['protected_discount']==0
    w,sem=weights(e,raw,out,labels)
    assert (w[sem>0]==1).all()
    print('forward',float(loss.detach()),counts)
    invariant(out)
    assert set(WEIGHTS)==set(terms) and torch.isfinite(loss)
    (loss+control).backward()
    assert magnitude(net.uniform)>0 and not ({id(p) for p in net.uniform.parameters()}&{id(p) for p in net.branch.parameters()})
    info=audit(net)
    assert all(x>0 for x in info['grads'].values())
    params=sum(p.numel() for p in net.branch.parameters())
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    with torch.no_grad(),amp('cpu'):
        y=net(raw)
        invariant(y)
        steps,cams,scans,depth=raw
        other=(steps,{k:255-v if k[0]>60 else v for k,v in cams.items()},
               {i:(torch.zeros_like(x),c) if i>60 else (x,c) for i,(x,c) in scans.items()},
               {i:torch.full_like(d,256.) if i>60 else d for i,d in depth.items()})
        z=net(other)
        assert torch.equal(y['original_chart'],out['original_chart'])
        assert torch.equal(y['original'],out['original'])
        for k in ('road','edge','free','occ','height','label','divider'):
            assert torch.equal(y[k][0],z[k][0])
        assert not torch.equal(y['occ'][1:],z['occ'][1:])
    print('PASS',params,float(norm))
    save(WEB/'paired-test.json',dict(info,params=params,loss=float(loss.detach()),counts=counts,
                                 causal=True,frames=len(raw[0]),tag=e['tag'],norm=float(norm)))


if __name__=='__main__':test()
