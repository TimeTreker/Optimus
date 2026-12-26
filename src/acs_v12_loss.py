"""V1.2 training objectives. Teacher data is consumed strictly after student readout."""
import torch
from torch import nn
from torch.nn import functional as F
from acs_native import N,loss_terms
from acs_v12_labels import GH,GW,BIN
from train_acs_native_points import NativePoints

WEIGHTS=dict(plan=1.,cl=.10,mv=.04,temp=.02,mask=.03,vehicle=.1,
             depth=.12,reliability=.025,surface=.15,road=.04,boundary=.06,divider=.06,
             lane=.14,geometry=.12,link=.14,dynamic=.04,velocity=.04,future=.08,change=.04)


class SurfaceTeacher(nn.Module):
    """Frozen P1 point features pooled into the common BEV, never a student input."""
    def __init__(self):
        super().__init__()
        self.encoder=NativePoints()
        self.encoder.load_state_dict(torch.load('/points.pt',weights_only=True,map_location='cpu')['model'])
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self,p,index,batch):
        features=self.encoder.point(p).float().unflatten(-1,(16,8)).mean(-1)
        out=features.new_zeros((batch*7*N,16))
        out.scatter_reduce_(0,index[:,None].expand_as(features),features,'amax',include_self=False)
        return out.view(batch,7,N,16)


def focal(logits,y):
    bce=F.binary_cross_entropy_with_logits(logits,y.float(),reduction='none')
    return bce*(1-(-bce).exp()).square()


def depth_pairs(out,raw):
    pairs=[(m,raw[3][i][k]) for (i,k),m in out['geometry'].items()
           if i in raw[3] and i in raw[2]]
    if not pairs:
        return None
    geom=torch.stack([p[0] for p in pairs])
    depth=torch.stack([p[1] for p in pairs]).to(geom.device,non_blocking=True)
    return geom,depth,(depth>.5)&(depth<55)


def train_terms(net,out,raw,aux,y,ok,expert,held,teacher,point_teacher,labels,dense):
    terms,counts=loss_terms(net,out,y,ok,aux,teacher,held,expert,dense=dense)
    device=out['feature'].device
    labels={k:v.to(device,non_blocking=True) for k,v in labels.items()}
    B=len(y)
    nums={}
    def add(name,per,mask,scale=None):
        mask=mask.expand_as(per)
        w=mask.float()
        if scale is not None:
            w=w*scale
        terms[name]=(per*w).sum()/w.sum().clamp_min(1.e-5)
        nums[name]=mask.sum()
    if expert:
        add('vehicle',F.huber_loss(out['vehicle'],y.to(device),reduction='none').mean(2),
            ok.to(device)&out['available'][:,None])
    pairs=depth_pairs(out,raw)
    if pairs is not None:
        geom,depth,measured=pairs
        # The 4x4 pixel z-buffer contains just the nearest visible return.
        err=geom[:,0]+2.5-depth.log()
        add('depth',F.smooth_l1_loss(err,torch.zeros_like(err),reduction='none',beta=.2),measured)
        trust=torch.exp(-err.detach().abs()/.22)
        add('reliability',F.binary_cross_entropy_with_logits(geom[:,1],trust,reduction='none'),measured)
    state=labels['state'].long()
    valid=labels['valid']&out['available'][:,None]
    present=state[:,0]
    balance=out['xy'].new_tensor([.016,1.,5.,.5])
    def classes(logits,target):
        return F.cross_entropy(logits.float().reshape(-1,4),target.reshape(-1),reduction='none').view_as(target)
    add('surface',classes(out['surface'],present),valid[:,0:1],balance[present])
    mask=labels['maps'][...,0].bool()&valid[:,0:1]
    for j,k in enumerate(('road','boundary','divider')):
        t=labels['maps'][...,j+1].float()
        add(k,F.binary_cross_entropy_with_logits(out['chart'][...,j],t,reduction='none'),mask,
            1+t*(0,4,14)[j])
    flow=labels['flow']
    known=(flow[...,0]>0)&valid[:,0:1]
    add('dynamic',F.binary_cross_entropy_with_logits(out['flow'][...,0],flow[...,1],reduction='none'),
        known,1+4*flow[...,1])
    add('velocity',F.huber_loss(out['flow'][...,1:],flow[...,2:],reduction='none').mean(2),
        known,.1+.9*flow[...,1])
    slot=labels['slot']
    lanes=labels['mask']&valid[:,0:1]
    pos=out['score'].new_zeros(out['score'].shape)
    pos.scatter_add_(1,slot,lanes.float())
    area=mask.reshape(B,GH,2,GW,2).any((2,4)).reshape(B,-1,1).expand(-1,-1,BIN).reshape(B,-1)
    act=area|(pos>0)
    # Normalize the dense focal loss by actual lanes rather than all background anchors.
    nums['lane']=act.sum()
    terms['lane']=(focal(out['score'],pos)*act).sum()/pos.sum().clamp_min(B)
    xy,logdev,code=net.lanes.decode(out['tile'],slot)
    delta=F.smooth_l1_loss(xy,labels['centers'],reduction='none',beta=.4).mean(-1)
    add('geometry',(.5*delta+.5*(delta*(-logdev).exp()+logdev)).mean(-1),lanes)
    n=slot.shape[1]
    axis=torch.arange(n,device=device)
    src=axis[:,None].expand(n,n).flatten()
    dst=axis[None,:].expand(n,n).flatten()
    logits=net.lanes.edges(xy.transpose(0,1),code.transpose(0,1),src,dst).T.reshape(B,n,n)
    known,edges=labels['links'].unbind(1)
    known=known&lanes[:,:,None]&lanes[:,None,:]
    add('link',F.binary_cross_entropy_with_logits(logits,edges.float(),reduction='none'),known,1+5*edges.float())
    forecast=out['forecast']
    target=point_teacher(labels['points'],labels['indices'],B)
    if net.options.future:
        after=state[:,1:]
        useful=valid[:,1:,None]&valid[:,0:1,None]
        changes=target[:,1:]-target[:,:1]
    else:
        after=present[:,None].expand(-1,6,-1)
        useful=valid[:,0:1,None].expand(-1,6,-1)
        changes=target[:,:1].expand(-1,6,-1,-1)
    visible=useful&(after>0)
    add('future',classes(forecast[...,:4],after),visible,balance[after])
    overlap=visible&(present[:,None]>0)
    add('change',F.smooth_l1_loss(forecast[...,4:].float(),changes,reduction='none',beta=.05).mean(-1),
        overlap,1+3*flow[:,None,:,1])
    if nums:
        counts.update(zip(nums,torch.stack(list(nums.values())).tolist()))
    terms={k:v for k,v in terms.items() if counts.get(k,0)}
    return terms,counts,sum(WEIGHTS[k]*v for k,v in terms.items()) if terms else None
