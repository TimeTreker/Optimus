"""Fine-tune traffic-light pixels against lookalikes mined only from the Town15 fit split."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from bev_policy import CAMERAS
from export_road_context import RoadContext
from pack_town15_rare_pixels import PATCH, SIZE, light_mask
from project_road_camera import mount_matrix, transform
from rare_image_semantics import RarePixelRefiner, signal_support
from town15_fit_cache import atomic_json
from train_town15_rare_pixels import Patches, image_tensor


class MineFrames(Dataset):
    def __init__(self,rows,plan,bases,archive):
        self.rows=[(row,view) for row in rows for view in CAMERAS]
        self.specs=plan['routes']
        self.housings=np.asarray([(light['xyz'],light['extent']) for light in plan['light_housings']])
        self.centers=self.housings[:,0]
        self.bases=bases
        self.archive=archive

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row,view=self.rows[index]
        path=self.archive/row['route']/row['files'][view]
        rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        pose=row['pose']
        xyz=np.asarray(pose['xyz_m'])
        ego=transform(xyz,yaw_deg=math.degrees(pose['yaw_rad']),pitch_deg=pose['pitch_deg'],roll_deg=pose['roll_deg'])
        cal=self.specs[row['route']]['calibration'][view]
        focal=SIZE[0]/(2.*math.tan(math.radians(float(cal['attributes']['fov']))/2.))
        near=np.flatnonzero(np.linalg.norm(self.centers[:,:2]-xyz[:2],axis=1)<67.)
        bases=self.bases[np.linalg.norm(self.bases[:,:2]-xyz[:2],axis=1)<68.]
        mask,_=light_mask(rgb,np.linalg.inv(ego@mount_matrix(cal)),focal,bases,self.housings,near)
        return rgb.transpose(2,0,1).copy(),mask


@torch.inference_mode()
def mine(model,source,path):
    width,height=PATCH
    total=crops=0
    yy,xx=np.ogrid[:SIZE[1],:SIZE[0]]
    with path.open('wb') as destination:
        for images,packed in source:
            rgb=image_tensor(images,'cpu')
            with torch.autocast('cpu',dtype=torch.bfloat16):
                signal=model(rgb)[:,0].float()
            support=signal_support(rgb,'lens_and_housing')
            valid=(packed==1)&(support | (signal>2.2))
            heat=signal.masked_fill(~valid,-30.).numpy()
            for image,labels,scores in zip(images.numpy(),packed.numpy(),heat,strict=True):
                for _ in range(2):
                    cy,cx=np.unravel_index(scores.argmax(),scores.shape)
                    if scores[cy,cx]<-.5:
                        break
                    top=min(max(cy-height//2,0),SIZE[1]-height)
                    left=min(max(cx-width//2,0),SIZE[0]-width)
                    sl=np.s_[top:top+height,left:left+width]
                    scores[(abs(yy-cy)<42)&(abs(xx-cx)<51)]=-30.
                    if (labels[sl]==2).any():
                        continue
                    patch=np.dstack((image.transpose(1,2,0)[sl],labels[sl]))
                    destination.write(patch.tobytes())
                    crops+=1
            total+=len(images)
            if total//1000>(total-len(images))//1000:
                print(json.dumps({'mined_views':total,'hard_negative_patches':crops}),flush=True)
    return crops


def supervise(model,positive,negative,indices,rng,args):
    parameters=[parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=args.learning_rate,weight_decay=.001)
    steps=math.ceil(len(negative)/48)
    results=[]
    for number in range(1,args.epochs+1):
        model.train()
        incoming=rng.permutation(len(negative))
        losses=[]
        for batch in np.array_split(incoming,steps):
            rows=[negative[index] for index in batch]
            rows.extend(positive[index] for index in rng.choice(indices,32,replace=True))
            rgb,packed=(torch.from_numpy(np.stack(values)) for values in zip(*rows))
            rgb=image_tensor(rgb,'cpu')
            if rng.random()<.5:
                rgb,packed=rgb.flip(-1),packed.flip(-1)
            target=packed&3
            fg,bg=target==2,target==1
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cpu',dtype=torch.bfloat16):
                score=model(rgb)[:,0].float()
            probability=score.sigmoid()
            positive_loss=(F.softplus(-score)*(1-probability).square()*fg).sum()/fg.sum().clamp_min(1)
            positive_overlap=(2*(probability*fg).sum()+1.)/((probability*(fg|bg)).sum()+fg.sum()+1.)
            hard=score.masked_fill(~bg,-20).flatten(1).topk(64,dim=1,sorted=False).values
            negative_loss=(F.softplus(hard)*hard.sigmoid().square()).mean()
            loss=positive_loss+1.3*negative_loss+.19*(1-positive_overlap)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite traffic-light fine-tuning loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,3.)
            optimizer.step()
            losses.append(float(loss.detach()))
        row={'signal_specialist_epoch':number,'training_loss':float(np.mean(losses))}
        results.append(row)
        print(json.dumps(row),flush=True)
    return results


def main(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(395)
    cv2.setNumThreads(1)
    rng=np.random.default_rng(395)
    plan=json.loads(args.plan.read_text())
    manifest=json.loads((args.pack/'manifest.json').read_text())
    context=RoadContext(args.map.read_text())
    checkpoint=torch.load(args.initial,map_location='cpu',weights_only=True)
    if len({context.map_sha256,manifest['map_sha256'],checkpoint['map_sha256'],plan['map_sha256']})!=1:
        raise ValueError('Signal hard negatives and initial fit need the same Town15 release')
    bases=np.asarray([item['world'] for item in context.signals if item['kind']=='traffic_light'])
    model=RarePixelRefiner().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint['weights'])
    args.output.mkdir(exist_ok=False)
    if args.mined_from is not None:
        previous=json.loads((args.mined_from/'report.json').read_text())
        previous_model=torch.load(args.mined_from/'specialist.pt',map_location='cpu',weights_only=True)
        if previous_model['map_sha256']!=context.map_sha256:
            raise ValueError('The existing hard negatives belong to another map')
        negative_file=args.mined_from/'signal-negatives.bin'
        count,frame_count=previous['hard_negative_patches'],previous['mining_fit_frames']
    else:
        pool=plan['fit']
        xyz=np.asarray([row['pose']['xyz_m'] for row in pool])
        nearest=cKDTree([light['xyz'][:2] for light in plan['light_housings']]).query(xyz[:,:2])[0]
        sample=np.r_[rng.choice(np.flatnonzero(nearest<45.),600,replace=False),
                     rng.choice(np.flatnonzero(nearest>=45.),1400,replace=False)]
        source=MineFrames([pool[index] for index in sorted(sample)],plan,bases,args.archive)
        negative_file=args.output/'signal-negatives.bin'
        count=mine(model,DataLoader(source,batch_size=20,num_workers=5),negative_file)
        frame_count=len(sample)
    if count<500:
        raise RuntimeError(f'Only {count} valid signal hard negatives were found')
    shape=manifest['patch_shape']
    positives=np.load(args.pack/'training-positive.npy',allow_pickle=False)
    positive=Patches(args.pack/'training.bin',(len(positives),*shape))
    negative=Patches(negative_file,(count,*shape))
    history=supervise(model,positive,negative,np.flatnonzero(positives[:,0]>0),rng,args)
    temporary=args.output/'specialist.partial'
    torch.save({'weights':model.state_dict(),'init_epoch':checkpoint['epoch'],'map_sha256':context.map_sha256},temporary)
    temporary.replace(args.output/'specialist.pt')
    atomic_json(args.output/'report.json',{'hard_negative_patches':count,'mining_fit_frames':frame_count,
                 'init_epoch':checkpoint['epoch'],'history':history,'map_sha256':context.map_sha256})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('plan','map','archive','pack','initial','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--threads',type=int,default=14)
    parser.add_argument('--epochs',type=int,default=5)
    parser.add_argument('--mined-from',type=Path)
    parser.add_argument('--learning-rate',type=float,default=.00036)
    main(parser.parse_args())
