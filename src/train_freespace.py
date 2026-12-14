"""Fit the free-space head on archived Town15 sensors and cached BEV features."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from bev_policy import X_RANGE, Y_RANGE
from export_road_context import RoadContext
from freespace_head import CLASSES, FREE, OCCUPIED, OUTSIDE_ROAD, SIZE, FreespaceHead, freespace_loss
from freespace_targets import FreespaceTargets
from refine_town15_perception import cache_batches
from town15_fit_cache import atomic_json
from train_joint_bev import load_model
from train_town15_full_fit import CachedFrames, RecordedImages, fused_batch


class LabelledFrames(Dataset):
    def __init__(self, recorded, selected, target):
        self.recorded,self.selected,self.target = recorded,selected,target

    def __len__(self):
        return len(self.selected)

    def __getitem__(self,index):
        row_index = self.selected[index]
        episode,frame = self.recorded.indices[row_index]
        route = self.recorded.episodes[episode]
        row = route['rows'][frame]
        cloud = np.load(route['directory']/row['files']['lidar'],allow_pickle=False)
        classes, road, supported = self.target.label(row['label_pose'],cloud,self.recorded.calibration['lidar'])
        return row_index,classes,road,supported


@torch.no_grad()
def prepare(dataset, recorded, target, indices, model, prior, args):
    buffers = ([],[],[],[],[])
    started = time.monotonic()
    loader = DataLoader(LabelledFrames(recorded,indices,target),batch_size=args.batch_size,num_workers=args.workers)
    for step,(image_ids,classes,road,supported) in enumerate(loader):
        _, batch = next(cache_batches(dataset,image_ids.numpy(),args.device,len(image_ids)))
        with torch.autocast(args.device,dtype=torch.bfloat16,enabled=args.device=='cuda'):
            shared,detail = fused_batch(model,batch,prior)
        for buffer,part in zip(buffers,(shared.half().cpu(),detail.half().cpu(),classes,road,supported),strict=True):
            buffer.append(part)
        if step % 36 == 0:
            print(json.dumps({'prepared':sum(map(len,buffers[2])),'total':len(indices),'seconds':round(time.monotonic()-started)}),flush=True)
    return tuple(torch.cat(buffer) for buffer in buffers)


def accumulate(logits, road_logits, label, road, baseline_road=None):
    pred = logits.argmax(dim=1)
    confusion = torch.bincount((label.long()*len(CLASSES)+pred).flatten(),minlength=len(CLASSES)**2).reshape(len(CLASSES),-1)
    surface = (label == FREE) | (label == OUTSIDE_ROAD)
    road_candidates = [road_logits >= 0.]
    if baseline_road is not None:
        road_candidates.append(baseline_road)
    tallies = [[int((candidate & road & surface).sum()),int(((candidate | road) & surface).sum())]
               for candidate in road_candidates]
    return confusion.cpu().numpy(),np.asarray(tallies)


def summarize(confusion, tallies):
    results = {}
    for index,kind in enumerate(CLASSES):
        true = int(confusion[index,index])
        actual, detected = int(confusion[index].sum()),int(confusion[:,index].sum())
        results[kind] = {'target_cells':actual,'predicted_cells':detected,'iou':true/max(1,actual+detected-true),
                         'precision':true/max(1,detected),'recall':true/max(1,actual)}
    return {'classes':results, 'confusion':confusion.tolist(), 'road_iou_observed':float(tallies[0,0]/max(1,tallies[0,1])),
            'occupied_predicted_free':int(confusion[OCCUPIED,FREE]),
            'unknown_predicted_free':int(confusion[0,FREE]),
            **({'previous_road_iou_observed':float(tallies[1,0]/max(1,tallies[1,1]))} if len(tallies)>1 else {})}


@torch.no_grad()
def evaluate(head, split, args):
    head.eval()
    confusion = np.zeros((len(CLASSES),len(CLASSES)),dtype=np.int64)
    tallies = np.zeros((1,2),dtype=np.int64)
    for start in range(0,len(split[0]),args.batch_size):
        batch = slice(start,start+args.batch_size)
        shared,detail = (part[batch].to(args.device).float() for part in split[:2])
        state,road = (part[batch].to(args.device) for part in split[2:4])
        with torch.autocast(args.device,dtype=torch.bfloat16,enabled=args.device=='cuda'):
            logits,road_logits = head(shared,detail)
        counts,stats = accumulate(logits,road_logits,state,road)
        confusion += counts
        tallies += stats
    return summarize(confusion,tallies)


def train(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(931409)
    rng = np.random.default_rng(931409)
    dataset = CachedFrames(args.cache)
    checkpoint = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    source = RecordedImages(dataset,checkpoint,args).recordings
    context = RoadContext(args.map.read_text())
    coverage = json.loads(args.coverage.read_text())
    if context.map_sha256 != coverage['map_sha256'] or context.map_sha256 != dataset.manifest['map_sha256']:
        raise ValueError('Map, coverage, and recorded training split disagree')
    target = FreespaceTargets(context,coverage)
    route_ids = dataset.arrays['route'][dataset.annotated_frames]
    validation_routes = rng.choice(np.unique(route_ids),36,replace=False)
    held = np.isin(route_ids,validation_routes)
    fit = np.sort(rng.choice(dataset.annotated_frames[~held],args.frames,replace=False))
    test = np.sort(rng.choice(dataset.annotated_frames[held],args.validation_frames,replace=False))
    args.output.mkdir(exist_ok=False)
    atomic_json(args.output/'split.json',{'train_indices':fit.tolist(),'validation_indices':test.tolist(),
                 'train_routes':sorted(set(map(int,dataset.arrays['route'][fit]))),
                 'validation_routes':sorted(set(map(int,dataset.arrays['route'][test])))})
    core = load_model(checkpoint).requires_grad_(False).eval().to(args.device)
    prior = checkpoint.get('use_odometry_prior',False)
    training = prepare(dataset,source,target,fit,core,prior,args)
    validation = prepare(dataset,source,target,test,core,prior,args)
    del core
    histogram = torch.bincount(training[2].long().flatten(),minlength=len(CLASSES))
    print(json.dumps({'training_frames':len(fit),'validation_frames':len(test),'label_counts':dict(zip(CLASSES,histogram.tolist()))}),flush=True)
    if not (histogram > 0).all() or not training[-1].any():
        raise ValueError('Expected observed training labels for all four classes')
    weights = (histogram.max()/histogram).sqrt().to(args.device).float()
    weights[OCCUPIED] *= 1.2
    head = FreespaceHead().to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=.00012)
    with args.checkpoint.open('rb') as stream:
        source_id = file_digest(stream,'sha256').hexdigest()
    history,best = [],-1.
    for epoch in range(1,args.epochs+1):
        head.train()
        loss_total = 0.
        order = rng.permutation(len(fit))
        for start in range(0,len(order),args.batch_size):
            ids = order[start:start+args.batch_size]
            shared,detail = (part[ids].to(args.device).float() for part in training[:2])
            labels,road = (part[ids].to(args.device) for part in training[2:4])
            if rng.random()<.5:
                shared,detail,labels,road = (part.flip(-1) for part in (shared,detail,labels,road))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(args.device,dtype=torch.bfloat16,enabled=args.device=='cuda'):
                logits, road_logits = head(shared,detail)
            loss = freespace_loss(logits,road_logits,labels.long(),road,weights)
            if not torch.isfinite(loss):
                raise RuntimeError('Free-space supervision produced a non-finite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),5.)
            optimizer.step()
            loss_total += float(loss.detach())*len(ids)/len(fit)
        schedule.step()
        result = evaluate(head,validation,args)
        history.append({'epoch':epoch,'loss':loss_total,'validation':result})
        score = .45*result['classes']['free']['iou']+.35*result['classes']['occupied']['iou']+.20*result['classes']['unknown']['iou']
        if score > best:
            best,selected = score,epoch
            torch.save({'base_sha256':source_id,'epoch':epoch,'classes':CLASSES,'size':SIZE,'bounds_m':(X_RANGE,Y_RANGE),
                        'state_dict':{key:value.detach().cpu() for key,value in head.state_dict().items()}},args.output/'freespace.tmp')
            (args.output/'freespace.tmp').replace(args.output/'freespace.pt')
        atomic_json(args.output/'progress.json',{'best_epoch':selected,'history':history})
        print(json.dumps({'epoch':epoch,'loss':loss_total,'classes':{k:v['iou'] for k,v in result['classes'].items()},
                          'best_epoch':selected}),flush=True)
    atomic_json(args.output/'training.json',{'selected_epoch':selected,'frames':len(fit),'validation_frames':len(test),
                'fit_planes':int(training[-1].sum()),'validation_planes':int(validation[-1].sum()),
                'label_counts':dict(zip(CLASSES,histogram.tolist())),'base_sha256':source_id,'history':history})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','cache','recordings','training-report','map','coverage','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--legacy-recordings',nargs='*',type=Path,default=[])
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--frames',type=int,default=7200)
    parser.add_argument('--validation-frames',type=int,default=900)
    parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--workers',type=int,default=8)
    args = parser.parse_args()
    if min(args.frames,args.validation_frames,args.epochs,args.batch_size) < 1 or args.workers < 0:
        parser.error('Expected positive train, validation, epoch and batch sizes')
    train(args)
