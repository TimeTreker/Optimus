"""Train the two RGB refinement channels on every verified synchronized archive frame."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from rare_image_semantics import RARE_NAMES, RarePixelRefiner
from town15_fit_cache import atomic_json


CUTS=(.25,.35,.45,.50,.55,.62,.70,.77,.84,.90)


class Patches(Dataset):
    def __init__(self,path,shape):
        self.data=np.memmap(path,dtype=np.uint8,mode='r',shape=shape)

    def __len__(self):
        return len(self.data)

    def __getitem__(self,index):
        value=self.data[index]
        return value[...,:3].transpose(2,0,1).copy(),value[...,3].copy()


class Validation(Dataset):
    def __init__(self,rows,root):
        self.rows,self.root=rows,root

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        bgr=cv2.imread(row['rgb'],cv2.IMREAD_COLOR)
        labels=cv2.imread(str(self.root/row['mask']),cv2.IMREAD_GRAYSCALE)
        return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB).transpose(2,0,1).copy(),labels


def unpack(packed):
    return torch.stack((packed&3,packed>>2),dim=1)


def image_tensor(image,device):
    return image.to(device, non_blocking=True,memory_format=torch.channels_last).float()/255.


def objective(logits, labels):
    logits=logits.float()
    fg,bg=labels==2,labels==1
    prob=logits.sigmoid()
    dims=(0,2,3)
    positives,negatives=fg.sum(dims),bg.sum(dims)
    pos=(F.softplus(-logits)*(1.-prob).square()*fg).sum(dims)/positives.clamp_min(1)
    neg=(F.softplus(logits)*prob.square()*bg).sum(dims)/negatives.clamp_min(1)
    overlap=(2.*(prob*fg).sum(dims)+1.)/((prob*(fg|bg)).sum(dims)+positives+1.)
    return (pos+1.5*neg+.35*(1.-overlap)*(positives>0)).mean()


def statistics(confusion):
    tp,fp,fn,tn=(int(v) for v in confusion)
    return {'accuracy':(tp+tn)/max(tp+fp+fn+tn,1),'precision':tp/max(tp+fp,1),'recall':tp/max(tp+fn,1),
            'iou':tp/max(tp+fp+fn,1),'f1':2*tp/max(2*tp+fp+fn,1),
            'tp':tp,'fp':fp,'fn':fn,'tn':tn}


def epoch(model, batches, args, optimizer):
    model.train()
    total,count=0.,0
    confusion=torch.zeros((2,4),dtype=torch.long,device=args.device)
    start=0
    for rgb,packed in batches:
        rgb=image_tensor(rgb,args.device)
        labels=unpack(packed.to(args.device,non_blocking=True))
        if bool(torch.rand(())<.5):
            rgb,labels=rgb.flip(-1),labels.flip(-1)
        brightness=.84+.32*torch.rand((len(rgb),1,1,1),device=rgb.device)
        rgb=(rgb*brightness).clamp_(0.,1.)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(args.device,dtype=torch.bfloat16):
            logits=model(rgb)
        loss=objective(logits,labels)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite rare class training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),4.)
        optimizer.step()
        with torch.no_grad():
            pred=logits>=0
            fg,bg=labels==2,labels==1
            dims=(0,2,3)
            confusion+=torch.stack(((pred&fg).sum(dims),(pred&bg).sum(dims),
                                    (~pred&fg).sum(dims),(~pred&bg).sum(dims)),dim=1)
        count+=len(packed)
        total+=float(loss.detach())*len(packed)
        if count//10000>start:
            start=count//10000
            print(json.dumps({'processed':count,'epoch_patches':len(batches.sampler)}),flush=True)
    return {'loss':total/count,'patches':count,
            'classes':{name:statistics(values) for name,values in zip(RARE_NAMES,confusion.cpu().tolist(),strict=True)}}


@torch.inference_mode()
def validate(model,batches,args):
    model.eval()
    cuts=CUTS if args.initial is None else (*CUTS,.92,.94,.95,.96,.97,.975,.98,.985,.99,.992,.995,.998)
    limits=torch.tensor(cuts,device=args.device).logit()
    bins=len(cuts)+1
    hist=torch.zeros((2,2,bins),dtype=torch.long,device=args.device)
    total,count=0.,0
    for rgb,packed in batches:
        labels=unpack(packed.to(args.device,non_blocking=True))
        with torch.autocast(args.device,dtype=torch.bfloat16):
            logits=model(image_tensor(rgb,args.device))
        scores=torch.bucketize(logits.float().contiguous(),limits,right=True)
        for index in range(2):
            for code in (1,2):
                keep=labels[:,index]==code
                hist[index,code-1]+=torch.bincount(scores[:,index][keep],minlength=bins)
        count+=len(rgb)
        total+=float(objective(logits,labels))*len(rgb)
    result={}
    for index,name in enumerate(RARE_NAMES):
        negatives,positives=hist[index].cpu().numpy()
        if positives.sum()==0:
            raise ValueError(f'Validation needs RGB-supported {name} pixels')
        rows={}
        for level,cut in enumerate(cuts,1):
            f=negatives[level:].sum()
            p=positives[level:].sum()
            rows[cut]=statistics((p,f,positives.sum()-p,negatives.sum()-f))
        key=max(rows,key=lambda cut:(rows[cut]['f1'],rows[cut]['precision']))
        result[name]={'cut':key,**rows[key]}
    return {'loss':total/count,'views':count,'classes':result}


def data_loader(dataset,args,*,sampler=None,batch_size=None):
    return DataLoader(dataset,batch_size=batch_size or args.batch_size,sampler=sampler,
                      num_workers=args.workers,pin_memory=args.device=='cuda',
                      persistent_workers=args.workers>0)


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(12033)
    cv2.setNumThreads(1)
    data=json.loads((args.dataset/'manifest.json').read_text())
    usage=data['usage']
    if usage['training_frames']<10000 or usage['training_camera_views']!=usage['training_frames']*4:
        raise ValueError('At least 10,000 distinct matched four-view frames must enter training')
    positives=np.load(args.dataset/'training-positive.npy',allow_pickle=False)
    patches=Patches(args.dataset/'training.bin',(len(positives),*data['patch_shape']))
    monitor=data_loader(Validation(data['validation'],args.dataset),args,batch_size=20)
    fitting=RarePixelRefiner().to(args.device,memory_format=torch.channels_last)
    initial_epoch=0
    if args.initial is not None:
        prior=torch.load(args.initial,map_location='cpu',weights_only=True)
        if prior['map_sha256']!=data['map_sha256'] or prior['frames']!=usage['training_frames']:
            raise ValueError('Continuation dataset differs from the initial Town15 fit')
        fitting.load_state_dict(prior['weights'])
        initial_epoch=prior['epoch']
    args.output.mkdir()
    optimizer=torch.optim.AdamW(fitting.parameters(),lr=args.learning_rate,weight_decay=.002)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=args.learning_rate*.177)
    rng=np.random.default_rng(12033)
    light=np.flatnonzero(positives[:,0]>0)
    lanes=np.flatnonzero(positives[:,1]>80)
    if len(light)<250 or len(lanes)<1000:
        raise RuntimeError(f'Insufficient positive support: {len(light)} light and {len(lanes)} lane patches')
    history={'data':usage,'provenance':data['provenance'],'classes':RARE_NAMES,'history':[],
             'map_sha256':data['map_sha256'],'frozen_sites_verified':data['frozen_sites_verified'],
             'initial_epoch':initial_epoch}
    best=-1.
    for number in range(1,args.epochs+1):
        # The base permutation presents every camera patch once. Extra examples counter rare pixels.
        order=rng.permutation(np.r_[np.arange(len(patches)),rng.choice(light,args.extra_lights,replace=True),
                                    rng.choice(lanes,args.extra_lanes,replace=True)])
        score_train=epoch(fitting,data_loader(patches,args,sampler=order.tolist()),args,optimizer)
        score_val=validate(fitting,monitor,args)
        scheduler.step()
        row={'epoch':number,'training':score_train,'validation':score_val}
        history['history'].append(row)
        average=(score_val['classes'][RARE_NAMES[1]]['f1'] if args.select_lane
                 else np.mean([record['f1'] for record in score_val['classes'].values()]))
        if average>best:
            best=average
            history['selected']=row
            checkpoint={'weights':fitting.state_dict(),'thresholds':tuple(score_val['classes'][name]['cut'] for name in RARE_NAMES),
                        'map_sha256':data['map_sha256'],'epoch':number,'frames':usage['training_frames']}
            temporary=args.output/'refiner.partial'
            torch.save(checkpoint,temporary)
            temporary.replace(args.output/'refiner.pt')
        atomic_json(args.output/'progress.json',history)
        print(json.dumps({'epoch':number,'training_loss':score_train['loss'],'validation_loss':score_val['loss'],
                          'training_accuracy':[values['accuracy'] for values in score_train['classes'].values()],
                          'validation_iou':[values['iou'] for values in score_val['classes'].values()],
                          'best':history['selected']['epoch']}),flush=True)
    atomic_json(args.output/'report.json',history)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--batch-size',type=int,default=80)
    parser.add_argument('--threads',type=int,default=20)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--extra-lights',type=int,default=5000)
    parser.add_argument('--extra-lanes',type=int,default=2500)
    parser.add_argument('--initial',type=Path)
    parser.add_argument('--select-lane',action='store_true')
    parser.add_argument('--learning-rate',type=float,default=.0013)
    train(parser.parse_args())
