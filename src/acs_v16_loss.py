"""Additional supervision operates only on the already computed lane outputs."""
import torch
import torch.nn.functional as F
from acs_v12_labels import BIN
from acs_staged import (weights as previous_weights, train_terms as previous_terms,
                        sensor_batch, amp, encode_images, magnitude, v12)
from acs_v14 import SOURCES


def weights(stage=1):
    assert stage==1
    return dict(previous_weights(1),length=.10,endpoint=.12,quality=.12,join=.06)


def optimizer(net,device):
    groups=[[],[],[]]
    for name,p in net.named_parameters():
        if p.requires_grad:
            groups[2 if name.startswith('lanes.') else int(name.startswith(('visual.','lidar.')))].append(p)
    return torch.optim.AdamW([dict(params=ps,lr=lr) for ps,lr in zip(groups,(1.e-4,1.e-5,4.e-4))],
                             weight_decay=.01,fused=device=='cuda')


def supervision(head,tile,labels,available):
    device=tile.device
    slots=labels['slot'].to(device)
    truth=labels['centers'].to(device)
    valid=labels['valid'][:,0].to(device)&available
    mask=labels['mask'].to(device)&valid[:,None]
    triples=labels['links'][:,1].to(device)&mask[:,:,None]&mask[:,None,:]
    g=head.geometry(tile,slots)
    target=truth.diff(dim=2).norm(dim=-1).sum(-1)
    near=((target-g['span']).abs()<=1.6).float()
    length=F.smooth_l1_loss(g['length'],target,beta=1.,reduction='none')/4
    length=length+.6*F.binary_cross_entropy_with_logits(g['gate'],near,reduction='none')
    ends=g['ends']
    endpoint=F.smooth_l1_loss(ends,truth[:,:,[0,-1]],beta=.4,reduction='none').mean((-1,-2))
    # Neither the quality loss nor its target backpropagates through geometry.
    distance=(g['xy'].detach()-truth).norm(dim=-1).mean(-1)
    soft=.5*torch.exp(-distance/1.5)+.5*torch.sigmoid((1-distance)*4)
    q=tile[...,-BIN:].flatten(1).gather(1,slots)
    quality=F.binary_cross_entropy_with_logits(q,soft,reduction='none')
    gap=ends[:,:,None,1]-ends[:,None,:,0]
    gt_gap=truth[:,:,None,-1]-truth[:,None,:,0]
    join=F.smooth_l1_loss(gap,gt_gap,beta=.5,reduction='none').mean(-1)
    terms,counts={},{}
    n,m=int(mask.sum()),int(triples.sum())
    if n:
        for k,v in [('length',length),('endpoint',endpoint),('quality',quality)]:
            terms[k]=(v*mask).sum()/n
            counts[k]=n
    if m:
        terms['join']=(join*triples).sum()/m
        counts['join']=m
    return terms,counts


def update(models,opt,clip,batch,state,device,stage=1,audit=False):
    assert stage==1
    net,teacher,points=models
    raw,aux,y,ok,labels=sensor_batch(batch,stage)
    assert not ok.any()
    burst=len(raw[1])>40 or sum(len(f.writes) for f in raw[0])>46
    if device=='cuda':
        spare=torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()-torch.cuda.memory_allocated()
        burst=burst or spare<27*2**30
    net.visual.set_grad_checkpointing(burst)
    net.writer.checkpoint_writes=burst
    net.writer.fast=device=='cuda'
    opt.zero_grad(set_to_none=True)
    with torch.no_grad(),amp(device):
        dense=encode_images(teacher,aux[0],device)
    w=weights()
    with amp(device):
        out=net(raw,state,auxiliary=True)
        # Focal targets describe existence. Quality has a separate loss.
        presence=dict(out,score=net.lanes.publish(out['tile'],False))
        terms,counts,_=previous_terms(net,presence,raw,aux,y,ok,False,clip.hold,teacher,points,labels,dense)
        assert not counts.get('plan') and not counts.get('vehicle')
        counts={k:v for k,v in counts.items() if k in w}
        extra,nums=supervision(net.lanes,out['tile'],labels,out['available'])
        terms.update(extra)
        counts.update(nums)
        assert set(terms)<=set(w)
        loss=sum(w[k]*v for k,v in terms.items()) if terms else None
    del dense
    result=dict(counts=counts,terms={k:float(v.detach()) for k,v in terms.items()},
                available=int(out['available'].sum()),loss=None)
    n=(out['support']>0).sum(0)
    result['routing']=dict(sources=list(SOURCES),support=n.tolist(),
                            gates=(out['gates'].float().sum(1)/n.clamp_min(1)).tolist())
    if loss is not None:
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite loss')
        loss.backward()
        result['norm']=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
        if audit:
            result['blocks']=[magnitude(b) for b in net.visual.blocks]
            result['routers']=[magnitude(x.gate) for x in net.fusion.blocks]
            result['grads']={k:magnitude(getattr(net,k)) for k in v12.MODULES}
            for name in ('length','endpoints','curve','quality','exist','link','sampling'):
                result['grads'][name]=magnitude(getattr(net.lanes,name))
            result['missing']=[k for k,p in net.named_parameters() if p.requires_grad and p.grad is None]
            assert all(p.grad is None for t in (teacher,points) for p in t.parameters())
        opt.step()
        result['loss']=float(loss.detach())
    if device=='cuda':
        torch.cuda.synchronize()
    return out['state'].detach() if out['state'] else None,result
