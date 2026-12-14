"""Fine-tune full-resolution scene segmentation on synchronized Town15 camera masks."""
import argparse
from bisect import bisect_right
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from bev_policy import CAMERAS
from export_road_context import RoadContext
from image_semantics import CLASS_NAMES, ImageSegmentationHead
from prepare_town15_segmentation_targets import lane_quads, build_one
from rare_image_semantics import RARE_CLASS_IDS, refine_pixels
from town15_fit_cache import atomic_json
from town15_scene_cache import read_rows
from town15_scene_targets import read
from train_temporal_scene import digest, weights
from train_town15_image_segmentation import Images, read_image, records, metrics
from train_town15_rare_pixels import objective


class PixelFrames(Dataset):
    def __init__(self,routes,rig,geometry,epoch):
        self.routes = [r for r in routes if r['masks']]
        self.offsets = np.cumsum([0]+[r['samples'] for r in self.routes]).tolist()
        self.rig,self.geometry,self.epoch = rig,geometry,epoch
        if not self.routes:
            raise ValueError('No verified synchronized native masks')
        if epoch:
            self.indices = np.arange(self.offsets[-1])
        else:
            self.indices = np.linspace(0,self.offsets[-1]-1,min(1200,self.offsets[-1]),dtype=int)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self,index):
        i = int(self.indices[index])
        k = bisect_right(self.offsets,i)-1
        item = self.routes[k]
        folder = Path(item['directory'])
        rows,_ = read_rows(folder,item['samples_sha256'],True)
        row = rows[i-self.offsets[k]]
        view = CAMERAS[(index+max(0,self.epoch-1))%len(CAMERAS)]
        files = dict(rgb=row['files'][view],mask=row['files']['semantic_'+view])
        job = dict(files={view:files}, pose=row['label_pose'])
        scene = build_one((folder,None,job,view,self.rig[view],*self.geometry,{},set()))
        rgb = read_image(folder/files['rgb'],'RGB').transpose(2,0,1)
        return rgb,scene


def epoch_pass(model, dataset, args, epoch, optimizer=None):
    fit = optimizer is not None
    model.train(fit)
    classes = len(CLASS_NAMES)
    error = torch.zeros((),device=args.device)
    matrix = torch.zeros(classes*classes,device=args.device,dtype=torch.long)
    order = np.arange(len(dataset))
    if fit:
        rng = np.random.default_rng(127+epoch)
        groups = [order[start:start+256] for start in range(0,len(order),256)]
        rng.shuffle(groups)
        order = np.concatenate([rng.permutation(part) for part in groups])
    loader = DataLoader(dataset,batch_size=args.batch_size,num_workers=args.workers,sampler=order.tolist(),
                        pin_memory=args.device=='cuda')
    weight = torch.ones(classes,device=args.device)
    weight[[5,6,7,11,12,14]] = 3.
    for step,values in enumerate(loader):
        rgb,labels = values[:2]
        rgb = rgb.to(args.device,non_blocking=True).float()/255.
        labels = labels.to(args.device,non_blocking=True).long()
        if fit:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(fit),torch.autocast(args.device,dtype=torch.bfloat16):
            if fit:
                scene,_ = model.decoder(rgb,*model.encode(rgb))
                rare = refine_pixels(model.rare_pixels,rgb,model.signal_refiner)
                mask = torch.stack([labels==k for k in RARE_CLASS_IDS],dim=1).long()+1
                mask.masked_fill_(labels[:,None]==255,0)
                cost = F.cross_entropy(scene.float(),labels,weight=weight,ignore_index=255)+.3*objective(rare,mask)
            else:
                scene,_ = model(rgb)
                cost = F.cross_entropy(scene.float(),labels,weight=weight,ignore_index=255)
        error += cost.detach()*len(rgb)
        if fit:
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
            optimizer.step()
        else:
            pred = scene.argmax(1)
            valid = labels!=255
            matrix += torch.bincount(classes*labels[valid]+pred[valid],minlength=classes*classes)
        if fit and step%500==0:
            print('semantic',epoch,step,'loss',float(cost.detach()),flush=True)
    score = dict(loss=error.item()/len(dataset),images=len(dataset))
    if not fit:
        result = metrics(matrix.view(classes,classes).cpu().numpy(),[0,0,0,0])
        result.pop('crosswalk')
        score.update(result)
    return score


def quality(val):
    return .5*val['miou']+.25*sum(val['per_class'][CLASS_NAMES[i]]['iou'] or 0. for i in RARE_CLASS_IDS)


def save(path,value):
    tmp = path.with_suffix('.tmp')
    torch.save(value,tmp)
    tmp.replace(path)


def train(args):
    torch.set_num_threads(5)
    torch.manual_seed(4116)
    initial = weights(args.segment)
    model = ImageSegmentationHead.from_checkpoint(initial).to(args.device)
    model.encoder.cpu_bf16 = args.device=='cpu'
    model.decoder.crosswalk.requires_grad_(False)
    # Native masks supervise the semantic decoder and the two rare classes.
    # The crosswalk-specific last layer receives no proxy "not crosswalk" labels.
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2.e-5,weight_decay=.001)
    if args.smoke:
        data,_,_ = records(args.smoke/'development',args.smoke/'development-labels','fit')
        small = Images(data[:4])
        print('smoke',epoch_pass(model,small,args,1,optimizer),epoch_pass(model,small,args,0)['miou'])
        return
    inventory = read(args.output/'inventory.json')
    context = RoadContext(args.map.read_text())
    rig = read(args.cache/'manifest.json')['sensor_rig']
    if inventory['map_sha256'] != initial['map_sha256'] or context.map_sha256 != inventory['map_sha256']:
        raise ValueError('Incorrect map')
    lanes,stripes = lane_quads(context)
    geometry = lanes,cKDTree(lanes.mean(1)[:,:2]),stripes,cKDTree(stripes.mean(1)[:,:2])
    val = PixelFrames(inventory['pixel_validation'],rig,geometry,0)
    folder = args.output/'pixels'
    folder.mkdir(exist_ok=True)
    identity = dict(segment=digest(args.segment),inventory=digest(args.output/'inventory.json'))
    if (folder/'resume.pt').exists():
        state = weights(folder/'resume.pt')
        report = state['report']
        if report['identity'] != identity:
            raise ValueError('Pixel checkpoint identity mismatch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
    else:
        baseline = epoch_pass(model,val,args,0)
        report = dict(identity=identity,initial=baseline,best=quality(baseline),selected_epoch=0,history=[])
        save(folder/'best.pt',initial)
        atomic_json(folder/'progress.json',report)
    for epoch in range(len(report['history'])+1,args.epochs+1):
        if epoch-1-report['selected_epoch'] >= args.patience:
            break
        start = time.monotonic()
        source = PixelFrames(inventory['routes'],rig,geometry,epoch)
        fit = epoch_pass(model,source,args,epoch,optimizer)
        scores = epoch_pass(model,val,args,0)
        q = quality(scores)
        report['history'].append(dict(epoch=epoch,train=fit,validation=scores,score=q,seconds=time.monotonic()-start))
        if q > report['best']:
            report.update(best=q,selected_epoch=epoch)
            value = dict(initial)
            value['model'] = {k:v for k,v in model.state_dict().items() if k.startswith(('decoder.','encoder.'))}
            value['rare_refinement'] = dict(initial['rare_refinement'],weights=model.rare_pixels.state_dict())
            if model.signal_refiner is not None:
                value['rare_refinement']['signal_weights'] = model.signal_refiner.state_dict()
            value['scene_epoch'] = epoch
            value['scene_fit_routes'] = [item['route'] for item in source.routes]
            value['scene_validation_routes'] = [item['route'] for item in val.routes]
            save(folder/'best.pt',value)
        save(folder/'resume.pt',dict(report=report,model=model.state_dict(),optimizer=optimizer.state_dict()))
        atomic_json(folder/'progress.json',report)
        print('semantic epoch',epoch,'score',q,'selected',report['selected_epoch'],flush=True)
    atomic_json(folder/'report.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('segment','map','cache','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--smoke',type=Path)
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--epochs',type=int,choices=range(1,501),metavar='1..500',default=500)
    parser.add_argument('--patience',type=int,default=6)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    train(parser.parse_args())
