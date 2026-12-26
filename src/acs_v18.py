"""V1.8 residual candidate scoring and geometry on the V1.7 perception model."""
import math
from collections import defaultdict
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from acs_v16 import (ExtentField, GH,GW,BIN, setup as original, extend,
                     student, NoTrajectory, VERSION,replace_head)
from acs_v17 import optimizer as previous_optimizer, RATES as previous_rates
from acs_v16_loss import weights as previous_weights

RATES=dict(previous_rates,detail=5.e-4)
CUT=.35
# Base probability below this cannot reach CUT, even at max residual +1.40.
FLOOR=.105
assert math.log(FLOOR/(1-FLOOR))+1.40 < math.log(CUT/(1-CUT))


def weights(stage=1):
    return dict(previous_weights(stage),rank=.15,fit=.12,shape=.16,turn=.05)


def suppress(xy,score):
    """Directed, whole-curve NMS. No cap on the number or position of lanes."""
    x=xy.detach().float().cpu().numpy()
    p=score.detach().float().cpu().numpy()
    mid=x[:,5:7].mean(1)
    u=x[:,-1]-x[:,0]
    lengths=np.linalg.norm(u,axis=1)
    u=u/np.maximum(lengths[:,None],1.e-5)
    bins=defaultdict(list)
    drop=[]
    for i in np.argsort(-p,kind='stable'):
        a,b=np.floor(mid[i]/1.6).astype(int)
        ids=[k for r in (a-1,a,a+1) for c in (b-1,b,b+1) for k in bins.get((r,c),())]
        if ids:
            q=np.asarray(ids)
            d=np.linalg.norm(x[q]-x[i],axis=-1)
            short=np.minimum(lengths[q],lengths[i])<5.
            dup=((u[q]@u[i]>.965)&(d.max(1)<np.where(short,1.05,1.60))&
                 (d.mean(1)<np.where(short,.68,1.06)))
            if dup.any():
                drop.append(int(i))
                continue
        bins[a,b].append(int(i))
    return drop


def pad(mask):
    counts=mask.sum(1)
    k=max(int(counts.max()),1)
    row,idx=torch.where(mask)
    rank=torch.arange(len(idx),device=idx.device)-(counts.cumsum(0)-counts)[row]
    slots=idx.new_zeros((len(mask),k))
    slots[row,rank]=idx
    return slots,torch.arange(k,device=idx.device)[None]<counts[:,None]


def bend(xy):
    vec=xy[...,-1,:]-xy[...,0,:]
    unit=vec/vec.norm(dim=-1,keepdim=True).clamp_min(.01)
    normal=torch.stack((-unit[...,1],unit[...,0]),-1)
    dev=((xy-xy[...,:1,:])*normal[...,None,:]).sum(-1).abs().amax(-1)
    return dev


class CandidateDetail(nn.Module):
    """Estimate existence, fit and smooth local shape using line-aligned BEV samples."""
    def __init__(self):
        super().__init__()
        self.proj=nn.Sequential(nn.Linear(64,32),nn.LayerNorm(32),nn.SiLU())
        self.local=nn.Sequential(nn.Linear(5*32+64+10+8+4+10,160),nn.LayerNorm(160),
            nn.SiLU(),nn.Linear(160,96),nn.LayerNorm(96),nn.SiLU())
        self.conf=nn.Linear(96,2)
        self.delta=nn.Linear(96,10)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        nn.init.zeros_(self.conf.weight)
        nn.init.constant_(self.conf.bias,math.log(.3/.7))
        # Cubic interpolation between five learned residual control points.
        basis=F.interpolate(torch.eye(5).view(1,5,1,5),size=(1,12),mode='bicubic',align_corners=True)
        self.register_buffer('basis',basis[0,:,0].T.contiguous())

    def forward(self,tile,slot,coords,xy):
        cell,ang=slot//BIN,slot%BIN
        rows=torch.arange(len(slot),device=slot.device)[:,None]
        feature=tile[...,:64]
        points=xy[:,:,[0,3,5,8,11]]
        grid=((points+20)/points.new_tensor([40.,20.])-1).flip(-1)
        local=self.proj(feature).transpose(1,2).reshape(len(tile),32,GH,GW)
        z=F.grid_sample(local,grid.flatten(1,2)[:,None],align_corners=False)
        z=z.squeeze(2).transpose(1,2).reshape(*slot.shape,5*32)
        pos=feature[rows,cell]
        direction=F.one_hot(ang,BIN).float()
        length=xy.diff(dim=2).norm(dim=-1).sum(-1)
        turn=bend(xy)
        short=((15.-length)/7.).clamp(0,1)
        raw=tile[rows,cell,ang-16]
        qual=tile[rows,cell,ang-8]
        geom=torch.stack([length/24,turn/2,raw/4,qual/4],-1)
        rel=(points-points[:,:,2:3]).flatten(2)/16.
        h=self.local(torch.cat([z,pos,coords[cell]*3,direction,geom,rel],-1))
        presence,quality=self.conf(h).float().unbind(-1)
        prob=.4*presence.sigmoid()+.6*quality.sigmoid()
        boost=((1.40+.60*short)*(prob-.3)).clamp(-.18,1.40)
        # Short segments and visibly curved centerlines can move further.
        strength=torch.maximum(short,((turn-.18)/.85).clamp(0,1))
        scale=.025+strength*1.25
        delta=self.delta(h).float().view(*slot.shape,5,2).tanh()
        residual=torch.einsum('tc,bncd->bntd',self.basis,delta)
        refined=xy+residual*scale[...,None,None]
        return dict(xy=refined,boost=boost,presence=presence,quality=quality,raw=raw,original=xy)


class Field18(ExtentField):
    def __init__(self,old):
        super().__init__(old)
        self.load_state_dict(old.state_dict(),strict=True)
        self.detail=CandidateDetail()

    def refine(self,tile,slots):
        with torch.autocast(tile.device.type,enabled=False):
            with torch.no_grad():
                g=super().geometry(tile.detach(),slots)
            r=self.detail(tile.detach(),slots,self.coords,g['xy'])
        return g,r

    def geometry(self,tile,slot):
        if self.training:
            return super().geometry(tile,slot)
        g,r=self.refine(tile,slot)
        xy=r['xy']
        return dict(g,xy=xy,length=xy.diff(dim=2).norm(dim=-1).sum(-1),
                    ends=xy[:,:,[0,-1]],presence=r['presence'],fit=r['quality'])

    def proposals(self,tile,initial):
        slots,valid=pad(initial.sigmoid()>=FLOOR)
        _,r=self.refine(tile,slots)
        delta=initial.new_zeros(initial.shape)
        delta.scatter_add_(1,slots,r['boost']*valid)
        scored=initial+delta
        final=scored.clone()
        for j in range(len(slots)):
            ok=valid[j]&(scored[j,slots[j]].sigmoid()>=CUT)
            sel=slots[j,ok]
            if len(sel)>1:
                drop=suppress(r['xy'][j,ok],scored[j,sel])
                if drop:
                    final[j,sel[drop]]=-30.
        return scored,final

    def forward(self,hidden):
        tile,score=super().forward(hidden)
        if self.training:
            return tile,score
        return tile,self.proposals(tile,score)[1]


def losses(head,tile,labels,available):
    # Supervision only. Inference proposal selection never uses slots from labels.
    device=tile.device
    known=labels['valid'][:,0].to(device)&available
    mask=labels['mask'].to(device)&known[:,None]
    truth=labels['centers'].to(device)
    slot=labels['slot'].to(device)
    n=int(mask.sum())
    if n==0:
        return {},{}
    base=tile.detach()
    with torch.no_grad():
        logits=head.publish(base)
        area=labels['maps'].to(device)[...,0].bool().reshape(len(tile),GH,2,GW,2).any((2,4))
        area=area.flatten(1).repeat_interleave(BIN,1)
        near=slot[...,None]+slot.new_tensor([-GW*BIN,-BIN,0,BIN,GW*BIN])
        dense=torch.zeros_like(logits)
        dense.scatter_add_(1,near.clamp(0,logits.shape[1]-1).flatten(1),
                          mask[...,None].expand_as(near).float().flatten(1))
        choose=(dense>0)|((logits.sigmoid()>=FLOOR)&area&known[:,None])
        candidates,valid=pad(choose)
    _,r=head.refine(base,candidates)
    xy=r['xy']
    with torch.no_grad():
        cost=(xy.detach()[:,:,None]-truth[:,None]).norm(dim=-1).mean(-1)
        cost.masked_fill_(~mask[:,None],1.e4)
        dist=cost.amin(2)
        annotated=((candidates[:,:,None]==slot[:,None])&mask[:,None]).any(-1)
        fit=torch.sigmoid((.83-dist)*5.)
        # A good geometric neighbour must not be a hard negative.
        present=torch.maximum(annotated.float(),torch.sigmoid((.62-dist)*7.))
        weight=valid.float()*(1.+present*2.)
        risk=(weight.sum()).clamp_min(1.)
    terms={}
    for name,key,target in [('rank','presence',present),('fit','quality',fit)]:
        terms[name]=(F.binary_cross_entropy_with_logits(r[key],target,reduction='none')*weight).sum()/risk
    _,reg=head.refine(base,slot)
    pred=reg['xy']
    w=mask.float()*(1.+(truth.diff(dim=2).norm(dim=-1).sum(-1)<8.).float()+2.*(bend(truth)>.45).float())
    pt=F.smooth_l1_loss(pred,truth,beta=.25,reduction='none').mean(-1)
    terms['shape']=((pt.mean(-1)+.3*pt[:,:,[0,-1]].mean(-1))*w).sum()/w.sum()
    d1=pred.diff(dim=2)
    d2=truth.diff(dim=2)
    heading=1.-F.cosine_similarity(d1,d2,dim=-1,eps=1.e-4)
    curvature=F.smooth_l1_loss(d1.diff(dim=2),d2.diff(dim=2),beta=.10,reduction='none')
    terms['turn']=((heading.mean(-1)+curvature.mean((-1,-2)))*w).sum()/w.sum()
    k=int(valid.sum())
    return terms,dict(rank=k,fit=k,shape=n,turn=n)


def install(net,device):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device=='cuda' else []):
        torch.manual_seed(181701)
        net.lanes=Field18(net.lanes).to(device)
    return net


def setup(device):
    net,teacher,points=original(device)
    return install(net,device),teacher,points


def load_model(path,new=True,device='cpu'):
    assert new
    ck=torch.load(path,map_location='cpu',weights_only=True)
    s=ck['progress']
    assert s['arch']==VERSION and s['scheme']=='V1.8'
    net=student()
    net.planner=NoTrajectory()
    net=install(replace_head(extend(net,'cpu'),'cpu'),'cpu')
    net.load_state_dict(ck['model'],strict=True)
    net.writer.fast=device=='cuda'
    return net.to(device).eval(),s['steps'],s['trained']


def optimizer(net,device):
    branch=net.lanes.detail
    branch.requires_grad_(False)
    opt=previous_optimizer(net,device)
    branch.requires_grad_(True)
    opt.add_param_group(dict(name='detail',params=list(branch.parameters()),lr=RATES['detail']))
    return opt


def finish(net,opt,count):
    if not count:
        return None
    blocks=[g['params'] for g in opt.param_groups]
    main=[p for name,p in net.named_parameters() if not name.startswith('lanes.detail.')]
    for params in (main,blocks[-1]):
        grads=[p.grad for p in params if p.grad is not None]
        if grads:
            torch._foreach_div_(grads,count)
    norm=torch.nn.utils.clip_grad_norm_(main,1.,error_if_nonfinite=True)
    torch.nn.utils.clip_grad_norm_(blocks[-1],1.,error_if_nonfinite=True)
    opt.step()
    return float(norm)


from acs_v16_loss import (sensor_batch, amp, encode_images, previous_terms, supervision,
                          SOURCES, magnitude, v12)


def backward(models,clip,batch,state,device,stage=1,audit=False):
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
        side,nums=losses(net.lanes,out['tile'],labels,out['available'])
        terms.update(side)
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
        if audit:
            result['blocks']=[magnitude(b) for b in net.visual.blocks]
            result['routers']=[magnitude(x.gate) for x in net.fusion.blocks]
            result['grads']={k:magnitude(getattr(net,k)) for k in v12.MODULES}
            for name in ('length','endpoints','curve','quality','exist','link','sampling','detail'):
                result['grads'][name]=magnitude(getattr(net.lanes,name))
            result['missing']=[k for k,p in net.named_parameters() if p.requires_grad and p.grad is None]
            assert all(p.grad is None for t in (teacher,points) for p in t.parameters())
        result['loss']=float(loss.detach())
    if device=='cuda':
        torch.cuda.synchronize()
    return out['state'].detach() if out['state'] else None,result

