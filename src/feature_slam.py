"""Local feature-map localization and mapping. No reference pose, route or SD in the matcher."""
import base64
import math

import torch

from metis_sensors import graph_logits

MAP_RUNS=('slam','slip','relocated')


def localize(enc,obs,mask,scan,previous,prior,forecast):
    """Use the feature map to disambiguate an innovation in the motion estimate."""
    info=dict(used=False,n=0,check=0,change=[0.,0.,0.],before=None,after=None)
    if previous is None or forecast is None or not prior.isfinite().all():
        return prior,info
    # A 1 m raster is unsuitable for measuring cm-scale motion on every frame.
    # Predict velocity from previous increments, independent of the image residual.
    error=forecast-prior
    distance=float(error[:,:2].norm())
    angle=abs(float(error[0,2]))
    if distance<.10 and angle<math.radians(.5):
        return prior,info
    if distance>.65 or angle>math.radians(3.):
        return prior,info
    valid=mask.sum(1)
    image=obs.sum(1)/valid.clamp_min(1.)
    pooled=torch.cat((image,scan),1)
    allowed=(valid[:,0]>0)&(scan[:,1:4].sum(1)==0)
    # Include the measured motion explicitly. Only interpolate between independent
    # hypotheses, never search freely for a warp that smooths away feature detail.
    proposals=prior+prior.new_tensor([0.,.5,.8,1.])[:,None]*error
    moved=enc.warp_old(previous.expand(len(proposals),-1,-1,-1),proposals)
    confidence=moved[:,-1:]
    features=moved[:,:-1]/confidence.clamp_min(.15)
    xy=torch.arange(32,device=obs.device)
    selected=allowed[0]&(confidence[:,0].amin(0)>.22)
    check=(xy[:,None]//3+2*(xy[None,:]//3))%4==0
    train=selected&~check
    test=selected&check
    info.update(n=int(train.sum()),check=int(test.sum()))
    if info['n']<50 or info['check']<16 or (train&(scan[0,0]>0)).sum()<8:
        return prior,info
    def objective(use):
        diff=(pooled-features)[:,:,use]
        d=torch.stack([x.square().mean(1).add(.0001).sqrt() for x in (diff[:,:16],diff[:,16:])])
        return d.clamp_max(.45).mean(2).T
    fit=objective(train)
    held=objective(test)
    score=(fit/fit[:1]).mean(1)
    k=int(score.argmin())
    if not k or score[k]>.98 or (fit[k]>fit[0]*1.008).any():
        return prior,info
    before,after=held[0],held[k]
    info.update(before=before.tolist(),after=after.tolist())
    if (after>before*1.008).any() or after.sum()>=.987*before.sum():
        return prior,info
    candidate=proposals[k:k+1]
    change=(candidate-prior)[0].tolist()
    change[2]=math.degrees(change[2])
    info.update(used=True,change=change)
    return candidate,info


def encode(x):
    return base64.b64encode((255*x.clamp(0,1)).round().byte().cpu().numpy().tobytes()).decode('ascii')


def innovation(past,weights,obs,scan):
    """An observation-only feature frame and its difference from the warped map."""
    support=past[:,-1:].clamp(0,1)
    normalized=past[:,:-1]/support.clamp_min(.15)
    alpha=weights.sum(1)
    measurement=torch.cat(((weights*obs).sum(1),alpha*scan),1)
    known=support>=.15
    residual=measurement-alpha*normalized*known
    return measurement,residual,alpha,support


class FeatureMap:
    """Match, then read, then commit, with a distinct state per experiment and clip."""
    def __init__(self,mode):
        self.mode=mode
        self.previous=None
        self.lanes=None
        self.last=None
        self.rates=[]

    def update(self,net,x,out,start,times):
        cam=out['camera']
        block=net.camera_map
        enc=net.scene.encoder
        images=cam['images']
        appearance,visible=block.sample(images,cam['coarse'])
        lidar=x['lidar'][x['back'][:,1]].float()
        aligned=[]
        records=[]
        feature_frames=[]
        for i,stamp in enumerate(times):
            sl=slice(i,i+1)
            k=i+start
            step=x['step'][sl].clone().float()
            dt=0. if self.last is None else stamp-self.last
            if self.last is None or not 0<stamp-self.last<=.35 or not step.isfinite().all():
                self.previous=self.lanes=None
                step.zero_()
                self.rates=[]
                dt=0.
            self.last=stamp
            bias=0.
            if self.mode!='slam' and k%8==4 and self.previous is not None:
                bias=1. if k%16==4 else -1.
                step+=bias*step.new_tensor([.16,.32,math.radians(.65)])
            obs,mask,scan=appearance[sl],visible[sl],lidar[sl]
            expected=torch.stack(self.rates).median(0).values*dt if len(self.rates)>=3 else None
            proposal,stats=localize(enc,obs,mask,scan,self.previous if self.mode!='slip' else None,step,expected)
            if dt>0:
                self.rates=(self.rates+[step/dt])[-3:]
            stats['bias']=bias
            prior=scan.new_zeros((1,5,32,32))
            lanes,self.lanes=net.integrate(cam['current'][sl],prior,proposal,self.lanes)
            prior,self.previous,w=block.write_stream(enc,obs,mask,scan,proposal,self.previous,lanes)
            aligned.append(torch.cat((lanes,prior),1))
            value,diff,weight,support=innovation(prior,w,obs,scan)
            # Reconstructing the memory from this observation must exactly match the committed map.
            expected=value+.94*(1-weight)*prior[:,:-1]
            assert (self.previous[:,:-1]-expected).abs().max()<1.e-5
            if self.mode=='slam':
                feature_frames.append(torch.cat((value,diff,weight,support),1))
                strength=diff.square().mean(1,keepdim=True).sqrt()
                stats.update(layer=encode(torch.cat((support,weight,strength*6),1)),
                             fresh=int(((weight>.05)&(support<.15)).sum()),
                             seen=int(((weight>.05)&(support>=.15)).sum()))
            records.append(stats)
        past=torch.cat(aligned)
        adjusted,_=block.estimate(images,cam['coarse'],lidar,past)
        y,mask=block.sample(images,adjusted)
        read,mass,_=block.attend(y,mask,lidar,past)
        weight=mass.sum(1).clamp(0,1)
        field=torch.cat(((y*mass).sum(1),read.sum(1),lidar*weight,weight),1)
        mapped=dict(delta=.25*block.integrate(field).tanh()*weight,mass=mass,past=past)
        shared=net.map(cam['prior_shared'],torch.stack((cam['current'],past[:,:5],x['sd']),1))
        logits=net.query_refine(graph_logits(net.scene,shared,out['detail']),cam['sensor'],out['bank'])
        return block.refine(logits,mapped),records,feature_frames
