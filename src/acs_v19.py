"""V1.9. Causal lane readout on the V1.8 perception training path."""
from collections import deque
import math
import torch
from torch import nn
import torch.nn.functional as F
import acs_v18 as old
from acs_v16 import ExtentField
from acs_native import rotxy,relative
from review_acs_v18_nms import narrow

RATES=dict(old.RATES,stability=3.e-4)
CUT=old.CUT


def weights(stage=1):
    return dict(old.weights(stage),short_axis=.12,local_fit=.12,order=.06,agreement=.04)


def vec(line):
    return line[...,-1,:]-line[...,0,:]


def span(line):
    return line.diff(dim=-2).norm(dim=-1).sum(-1)


def short(length):
    return ((10.-length)/2.).clamp(0.,1.)


def rotate(line,theta):
    center=line.mean(-2,keepdim=True)
    a,b=(line-center).unbind(-1)
    c,s=theta.cos()[...,None],theta.sin()[...,None]
    return center+torch.stack([c*a-s*b,s*a+c*b],-1)


class Field19(old.Field18):
    def __init__(self,base):
        super().__init__(base)
        self.stability=nn.Sequential(nn.Linear(64+10+8+10,96),nn.LayerNorm(96),nn.SiLU(),
                                     nn.Linear(96,48),nn.SiLU(),nn.Linear(48,2))
        nn.init.zeros_(self.stability[-1].weight)
        nn.init.zeros_(self.stability[-1].bias)

    def forward(self,hidden):
        # Inference uses release() with an explicit per-stream tape.
        return ExtentField.forward(self,hidden)

    def correct(self,tile,ids):
        with torch.autocast(tile.device.type,enabled=False):
            with torch.no_grad():
                g,r=self.refine(tile,ids)
                cell=ids//8
                feature=tile[torch.arange(len(ids),device=ids.device)[:,None],cell,:64].float()
                l=span(r['xy'])
                unit=F.normalize(vec(r['xy']),dim=-1)
                aux=torch.stack([l/30,old.bend(r['xy']),unit[...,0],unit[...,1],r['raw']/4,
                    r['presence'].sigmoid(),r['quality'].sigmoid(),g['dev'].mean(-1),
                    g['gate'].sigmoid(),short(l)],-1)
                inputs=torch.cat([feature,self.coords[cell]*3,F.one_hot(ids%8,8).float(),aux],-1)
            turn,q=self.stability(inputs.detach()).unbind(-1)
            rotation=.14*short(l)*turn.tanh()
            xy=rotate(r['xy'],rotation)
            return dict(g,xy=xy,length=l,ends=xy[:,:,[0,-1]],q=q,rotation=rotation,
                        presence=r['presence'],fit=r['quality'],boost=r['boost'])

    def geometry(self,tile,ids):
        if self.training:
            return ExtentField.geometry(self,tile,ids)
        return self.correct(tile,ids)


def install(net,device):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device=='cuda' else []):
        torch.manual_seed(181701)
        net.lanes=Field19(net.lanes).to(device)
    net.writer.fast=device=='cuda'
    return net


def setup(device):
    net,teacher,points=old.original(device)
    return install(net,device),teacher,points


def load_model(path,new=True,device='cpu'):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    s=ck['progress']
    assert new and s['scheme']=='V1.9' and s['arch']==old.VERSION
    net=old.student()
    net.planner=old.NoTrajectory()
    net=install(old.replace_head(old.extend(net,'cpu'),'cpu'),'cpu')
    net.load_state_dict(ck['model'],strict=True)
    net.writer.fast=device=='cuda'
    return net.to(device).eval(),s['steps'],s['trained']


def optimizer(net,device):
    extra=net.lanes.stability
    extra.requires_grad_(False)
    opt=old.optimizer(net,device)
    extra.requires_grad_(True)
    opt.add_param_group(dict(name='stability',params=list(extra.parameters()),lr=RATES['stability']))
    return opt


def finish(net,opt,count):
    if not count:return None
    blocks=[[p for g in opt.param_groups if g['name'] not in ('detail','stability') for p in g['params']],
            list(net.lanes.detail.parameters()),list(net.lanes.stability.parameters())]
    norms=[]
    for block in blocks:
        grads=[p.grad for p in block if p.grad is not None]
        if grads:torch._foreach_div_(grads,count)
        norms.append(torch.nn.utils.clip_grad_norm_(block,1.,error_if_nonfinite=True))
    opt.step()
    return float(norms[0])


def motion_pairs(truth,mask,frames):
    # Labels are for the loss/metrics only. Mutual nearest matching after odometry.
    if len(frames)<2:return None
    prev=torch.stack([rotxy(x.reshape(-1,2),relative(b.pose,a.pose)).reshape_as(x)
                      for x,a,b in zip(truth[:-1],frames,frames[1:])])
    cost=(truth[1:,:,None]-prev[:,None]).norm(dim=-1).mean(-1)
    cost.masked_fill_(~(mask[1:,:,None]&mask[:-1,None]),1.e4)
    err,j=cost.min(-1)
    match=cost.argmin(1).gather(1,j)==torch.arange(mask.shape[1],device=mask.device)
    valid=mask.new_tensor([not b.reset and 0<b.cap-a.cap<=150000 for a,b in zip(frames,frames[1:])])
    return j,match&(err<.55)&valid[:,None]


def extra_loss(head,tile,labels,available,frames):
    device=tile.device
    mask=labels['mask'].to(device)&(labels['valid'][:,0].to(device)&available)[:,None]
    n=int(mask.sum())
    if not n:return {},{}
    y=labels['centers'].to(device)
    anchor=labels['slot'].to(device)
    cell=anchor//8
    col=cell%50
    # Same direction, no wraparound between grid rows.
    slots=anchor[...,None]+anchor.new_tensor([0,-400,400,-8,8])
    good=mask[...,None]&torch.stack([mask,cell>=50,cell<4950,col>0,col<49],-1)
    slots=slots.clamp(0,39999)
    raw=head.publish(tile)
    valid=labels['maps'].to(device)[...,0].bool().reshape(len(tile),100,2,50,2).any((2,4))
    near,ok=old.pad((raw.sigmoid()>=.20)&valid.flatten(1).repeat_interleave(8,1)&available[:,None])
    ids=torch.cat([slots.flatten(1),near],1)
    ok=torch.cat([good.flatten(1),ok],1)
    cut=slots.shape[1]*5
    p=head.correct(tile,ids)
    xy=p['xy']
    q=p['q']
    with torch.no_grad():
        err=(xy[:,:,None]-y[:,None]).norm(dim=-1).mean(-1)
        cost=err.masked_fill(~mask[:,None],1.e4).amin(-1)
        target=.60*torch.sigmoid((.52-cost)*9)+.40*torch.sigmoid((.9-cost)*5)
        weight=ok.float()*(1.+target*2.)
    fit=(F.binary_cross_entropy_with_logits(q,target,reduction='none')*weight).sum()/weight.sum().clamp_min(1.)
    shape=slots.shape
    local=q[:,:cut].reshape(shape)
    dist=cost[:,:cut].reshape(shape)
    # Compare predictions that explain the same GT, discount adjacent distinct lanes.
    who=err.masked_fill(~mask[:,None],1.e4)[:,:cut].argmin(-1).reshape(shape)
    better=(dist[...,None,:]-dist[...,:,None]>.12)&(dist[...,:,None]<.8)
    pairs=good[...,None,:]&good[...,:,None]&better&(who[...,None,:]==who[...,:,None])
    order=(F.softplus(local[...,None,:]-local[...,:,None])*pairs).sum()/pairs.sum().clamp_min(1)
    main=xy[:,:cut:5]
    ref=F.normalize(vec(y),dim=-1)
    unit=F.normalize(vec(main),dim=-1)
    signed=ref[...,0]*unit[...,1]-ref[...,1]*unit[...,0]
    w=mask.float()*short(span(y))*(span(y)/1.5).clamp(0.,1.)
    errdir=F.smooth_l1_loss(unit,ref,beta=.05,reduction='none').sum(-1)
    direction=((errdir+.03*p['rotation'][:,:cut:5].abs())*w).sum()/w.sum().clamp_min(1.)
    # Couple adjacent local fits and signed direction errors only for stable reference pairs.
    align=motion_pairs(y,mask,frames)
    agreement=direction*0.
    if align is not None:
        j,same=align
        s=local[...,0].sigmoid()
        delta=(s[1:]-s[:-1].detach().gather(1,j)).abs()
        turn=(signed[1:]-signed[:-1].detach().gather(1,j)).abs()
        same=same.float()*w[1:]
        agreement=((delta+turn)*same).sum()/same.sum().clamp_min(1.)
    terms=dict(short_axis=direction,order=order,local_fit=fit,agreement=agreement)
    return terms,{k:n for k in terms}


def backward(models,clip,batch,state,device,stage=1,audit=False):
    # Retain the full original backward and the exact two-clip optimizer protocol.
    net=models[0]
    capture={}
    def remember(module,args,out):
        capture.update(tile=out['tile'].detach(),available=out['available'].detach())
    hook=net.register_forward_hook(remember)
    try:
        state,d=old.backward(models,clip,batch,state,device,stage,audit)
    finally:
        hook.remove()
    terms,counts=extra_loss(net.lanes,capture['tile'],batch[-1],capture['available'],batch[0][0])
    if terms:
        assert d['loss'] is not None
        w=weights()
        loss=sum(w[k]*v for k,v in terms.items())
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite correction loss')
        loss.backward()
        d['terms'].update({k:float(v.detach()) for k,v in terms.items()})
        d['counts'].update(counts)
        d['loss']+=float(loss.detach())
        if audit:
            d['grads']['stability']=old.magnitude(net.lanes.stability)
            d['missing']=[k for k,p in net.named_parameters() if p.requires_grad and p.grad is None]
    return state,d


class Tape:
    """Past observations only. Never feed a smoothed or rescued score back."""
    def __init__(self):
        self.items=deque(maxlen=3)

    def update(self,frame,xy,score,quality):
        if frame.reset or (self.items and (frame.index!=self.items[-1][0]+1 or
                not 0<frame.cap-self.items[-1][1]<=150000)):
            self.items.clear()
        total=torch.zeros_like(score)
        support=torch.zeros_like(score)
        delta=torch.zeros_like(score)
        unit=F.normalize(vec(xy),dim=-1)
        for _,cap,pose,oldxy,s in self.items:
            if not len(s) or not len(xy) or frame.cap-cap>350000:continue
            aligned=rotxy(oldxy.reshape(-1,2),relative(frame.pose,pose)).reshape_as(oldxy)
            oldunit=F.normalize(vec(aligned),dim=-1)
            # Chunked lengths keep memory bounded without dropping regions.
            dist=torch.cat([(a[:,None]-aligned[None]).norm(dim=-1).mean(-1) for a in xy.split(128)])
            d,k=dist.min(1)
            mutual=dist.argmin(0)[k]==torch.arange(len(xy),device=xy.device)
            match=(d<.66)&((unit*oldunit[k]).sum(-1)>.97)&mutual
            w=match.float()*(1.-.5*d.clamp(max=.66)/.66)
            delta+=w*(s[k]-score)
            total+=w
            support+=match
        # No recursion or carry-forward when this frame has no supporting prediction.
        self.items.append((frame.index,frame.cap,frame.pose,xy.detach(),score.detach()))
        strength=(support/2.).clamp(0.,1.)
        change=(.55*strength*delta/total.clamp_min(.01)).clamp(-.018,.045)
        return (score+change*torch.where(change>0,(quality+.45).clamp(max=1.),1.)).clamp(.0001,.9999),support


@torch.no_grad()
def release(net,out,frames,tape):
    head=net.lanes
    tile=out['tile']
    raw=head.publish(tile)
    ids,valid=old.pad(raw.sigmoid()>=old.FLOOR)
    g=head.correct(tile,ids)
    start=raw.gather(1,ids)
    gate=short(g['length'])
    base=start+g['boost']
    base=base+gate*(start-base).clamp_min(0.)
    q=g['q'].sigmoid()
    # Only small, geometrically supported changes to near-threshold short lines.
    quality_adjust=gate*((q-.48)*.38).clamp(-.035,.16)
    local=base+quality_adjust
    before=raw.clone()
    prior_score=raw.clone()
    published=raw.clone()
    rank_only=raw.clone()
    score_only=raw.clone()
    records=[]
    for j,f in enumerate(frames):
        mask=valid[j]
        idx=ids[j,mask]
        line=g['xy'][j,mask]
        prob=local[j,mask].sigmoid()
        qual=q[j,mask]
        now=prob.clone()
        evidence=prob>=.21
        current,support=tape.update(f,line[evidence],prob[evidence],qual[evidence])
        now[evidence]=current
        before[j,idx]=local[j,mask]
        post=local[j,mask].clone()
        changed=now!=prob
        post[changed]=torch.logit(now[changed])
        prior_score[j,idx]=post
        published[j,idx]=post
        score_only[j,idx]=post
        rank_only[j,idx]=local[j,mask]
        dropped=[]
        for final,values in ((rank_only,local[j,mask]),(score_only,post),(published,post)):
            visible=torch.where(values.sigmoid()>=CUT)[0]
            if len(visible)>1:
                # Geometric preference changes order only within conservative NMS.
                priority=values[visible]
                if final is not score_only:priority=priority+.55*(qual[visible]-.5)
                dropped=narrow(line[visible],priority)
                if dropped:final[j,idx[visible[dropped]]]=-30.
        records.append(dict(supported=int((support>0).sum()),promoted=int(((prob<CUT)&(now>=CUT)).sum()),
                            demoted=int(((prob>=CUT)&(now<CUT)).sum())))
    return dict(out,score=published,local=before,stabilized=prior_score,no_history=rank_only,no_order=score_only,trace=records)
