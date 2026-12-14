"""Learn a local arrow proposal score while retaining baseline vector regression."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from grounded_traffic import GroundProjection, PaintAnchorRanker
from refine_town15_perception import cache_batches, score
from town15_fit_cache import atomic_json
from traffic_vectors import SIZE, TrafficVectorHead
from train_grounded_traffic import NativeInputs
from train_joint_bev import load_model
from train_town15_full_fit import CUTS, CachedFrames, RecordedImages, center_targets, fused_batch


ARROW = 'direction_arrow'


@torch.no_grad()
def extract(recorded, ids, projection, args):
    native = []
    start = time.monotonic()
    for index, rgb, plane, _ in DataLoader(NativeInputs(recorded,ids),batch_size=args.batch_size,
                                            num_workers=args.workers,pin_memory=True):
        native.append(projection(rgb.to(args.device,non_blocking=True),plane.to(args.device,non_blocking=True)).half().cpu())
        if len(native) % 64 == 1:
            print(json.dumps({'observations':sum(map(len,native)),'total':len(ids),'seconds':round(time.monotonic()-start)}),flush=True)
    return torch.cat(native)


def anchor_loss(raw, arrow, divider, visible):
    arrows = center_targets(arrow[:,None])[:,0].bool()
    divider_centers = center_targets(divider[:,None])[:,0].bool()
    # The slight collar prevents a sub-cell displacement from competing as an unrelated negative.
    neighboring = F.max_pool2d(arrows[:,None].float(),3,stride=1,padding=1)[:,0].bool()
    local = F.max_pool2d(arrows[:,None].float(),9,stride=1,padding=4)[:,0].bool()
    positive = arrows & visible
    negative = ~neighboring & visible
    loss_positive = (F.softplus(-raw) * positive).sum() / positive.sum().clamp_min(1)
    losses = F.softplus(raw) * negative
    hard = losses.flatten(1).topk(18,dim=1).values.mean()
    difficult = (local | divider_centers) & negative
    local_loss = (losses * difficult).sum() / difficult.sum().clamp_min(1)
    return loss_positive + 2.5 * hard + .6 * local_loss + .4 * losses.mean()


@torch.no_grad()
def monitor(model, native, geometry, labels, decoder, args, *, threshold=None):
    model.eval()
    proposals = []
    cutoffs = None if threshold is None else {ARROW:threshold}
    for start in range(0,len(native),args.batch_size):
        crop = slice(start,start+args.batch_size)
        ground = native[crop].to(args.device).float()
        existing = geometry[crop].to(args.device).float()
        output = model.proposals(ground,existing)
        proposals.extend(decoder.decode({ARROW:output},cutoffs or {ARROW:min(CUTS)}))
    return score(proposals,labels,(ARROW,),cutoffs)


def train(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(100507)
    rng = np.random.default_rng(100507)
    dataset = CachedFrames(args.cache)
    checkpoint = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    recorded = RecordedImages(dataset,checkpoint,args).recordings
    support = json.loads(args.split.read_text())
    protected = set(support['separate_monitor_routes'])
    fit_route_mask = np.asarray([r['route'] not in protected for r in dataset.manifest['routes']])
    eligible = dataset.annotated_frames[fit_route_mask[dataset.arrays['route'][dataset.annotated_frames]]]
    arrow_col, divider_col = (dataset.kinds.index(k) for k in (ARROW,'lane_divider'))
    positives = eligible[dataset.arrays['class_counts'][eligible,arrow_col] > 0]
    backgrounds = eligible[dataset.arrays['class_counts'][eligible,arrow_col] == 0]
    train_ids = np.sort(np.r_[rng.choice(positives,min(len(positives),args.positives),replace=False),
                               rng.choice(backgrounds,min(len(backgrounds),args.negatives),replace=False)])
    valid_ids = np.asarray(support['monitor_frames'])
    args.output.mkdir(exist_ok=False)
    projection = GroundProjection(recorded.calibration).to(args.device)
    fit = extract(recorded,train_ids,projection,args)
    held = extract(recorded,valid_ids,projection,args)
    cached = load_model(checkpoint).to(args.device).eval()
    decoder = TrafficVectorHead.from_checkpoint(checkpoint['traffic_vectors']['heads'][0]).to(args.device).eval()
    geometry, labels = [], []
    with torch.no_grad(), dataset.reference_path.open('rb') as stream:
        for ids,batch in cache_batches(dataset,valid_ids,args.device,args.batch_size):
            with torch.autocast(args.device,dtype=torch.bfloat16,enabled=args.device=='cuda'):
                shared, detail = fused_batch(cached,batch,checkpoint.get('use_odometry_prior',False))
                geometry.append(decoder(detail,shared)[ARROW].half().cpu())
            labels.extend(dataset.references(ids,stream))
    frozen_geometry = torch.cat(geometry)
    del cached
    y_arrows, y_dividers = (torch.from_numpy(dataset.arrays['cells'][train_ids,col]).to(args.device)
                            for col in (arrow_col,divider_col))
    model = PaintAnchorRanker().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=.0002)
    schedule = None
    source_epoch, selected_epoch, baseline = 0, 0, None
    best, history = -1., []
    if args.warm_start is not None:
        source = torch.load(args.warm_start,map_location='cpu',weights_only=True)
        model.load_state_dict(source['state_dict'])
        source_epoch = selected_epoch = source['epoch']
        checked, _ = monitor(model,held,frozen_geometry,labels,decoder,args,threshold=source['threshold'])
        baseline = {'epoch':source_epoch,'monitor':checked['classes'][ARROW],'threshold':source['threshold']}
        best = checked['macro_f1']
        torch.save(source,args.output/'ranker.pt')
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=args.learning_rate*.1)
        print(json.dumps({'warm_start':baseline,'additional_epochs':args.epochs}),flush=True)
    for epoch in range(source_epoch+1,source_epoch+args.epochs+1):
        model.train()
        permutation = rng.permutation(len(train_ids))
        mean_loss = 0.
        for start in range(0,len(train_ids),args.batch_size):
            index = permutation[start:start+args.batch_size]
            ground = fit[index].to(args.device).float()
            y_a,y_l = y_arrows[index], y_dividers[index]
            if rng.random() < .5:
                ground = F.pixel_unshuffle(F.pixel_shuffle(ground,2).flip(-1),2)
                def mirror(cells):
                    return torch.where(cells>=0,cells.div(SIZE[1],rounding_mode='floor')*SIZE[1]+SIZE[1]-1-cells%SIZE[1],-1)
                y_a,y_l = mirror(y_a),mirror(y_l)
            ground[:,:20] *= .8 + .4 * torch.rand((len(index),1,1,1),device=args.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(args.device,dtype=torch.bfloat16,enabled=args.device=='cuda'):
                raw = model(ground)
            loss = anchor_loss(raw.float(),y_a,y_l,ground[:,20:].amax(1)>.5)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite arrow ranking loss at epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
            mean_loss += float(loss.detach())*len(index)/len(train_ids)
        stats,thresholds = monitor(model,held,frozen_geometry,labels,decoder,args)
        history.append({'epoch':epoch,'loss':mean_loss,'monitor':stats['classes'][ARROW],
                        'threshold':thresholds[ARROW],'learning_rate':optimizer.param_groups[0]['lr']})
        metric = stats['macro_f1']
        save_snapshot = epoch == source_epoch+args.epochs or (args.save_every and epoch % args.save_every == 0)
        if metric > best or save_snapshot:
            record = {'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                      'threshold':thresholds[ARROW],'epoch':epoch}
        if metric > best:
            best = metric
            selected_epoch = epoch
            torch.save(record,args.output/'ranker.tmp')
            (args.output/'ranker.tmp').replace(args.output/'ranker.pt')
        if save_snapshot:
            torch.save(record,args.output/f'epoch-{epoch:03d}.pt')
        if schedule is not None:
            schedule.step()
        atomic_json(args.output/'ranker-progress.json',{'frames':len(train_ids),'monitor_frames':len(valid_ids),
                    'baseline':baseline,'selected_epoch':selected_epoch,'history':history})
        print(json.dumps(history[-1]),flush=True)
    atomic_json(args.output/'ranker-training.json',{'frames':len(train_ids),'monitor_frames':len(valid_ids),'history':history,
                                                   'best_monitor_f1':best,'selected_epoch':selected_epoch,'baseline':baseline})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','cache','recordings','training-report','split','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--legacy-recordings',type=Path,nargs='*',default=[])
    parser.add_argument('--warm-start',type=Path,help='Continue from a selected arrow ranker checkpoint')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--positives',type=int,default=4500)
    parser.add_argument('--negatives',type=int,default=2700)
    parser.add_argument('--epochs',type=int,default=12,help='Number of epochs to train in this run')
    parser.add_argument('--learning-rate',type=float,default=.0016)
    parser.add_argument('--save-every',type=int,default=0,help='Also save checkpoints at this epoch interval')
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--workers',type=int,default=8)
    args = parser.parse_args()
    if min(args.epochs,args.batch_size,args.positives,args.negatives) < 1 or min(args.workers,args.save_every) < 0 or not 0. < args.learning_rate < 1.:
        parser.error('Expected positive training sizes and learning rate, and a nonnegative worker count')
    train(args)
