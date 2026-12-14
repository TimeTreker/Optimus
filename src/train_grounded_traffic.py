"""Train sensor-anchored Town15 road-paint vectors with recorded cameras and LiDAR."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from grounded_traffic import GROUND_CLASSES, GroundProjection, GroundedTrafficHead, estimate_surface
from refine_town15_perception import cache_batches, score
from town15_element_targets import GEOMETRIES
from town15_fit_cache import atomic_json
from traffic_vectors import SIZE, marking_region_loss, traffic_loss
from train_bev import read_camera_images
from train_joint_bev import load_model
from train_town15_elements import style_loss
from train_town15_full_fit import CUTS, CachedFrames, RecordedImages, center_targets, fused_batch, replay_indices


class NativeInputs(Dataset):
    def __init__(self, recordings, indices):
        self.recordings = recordings
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        episode, offset = self.recordings.indices[index]
        source = self.recordings.episodes[episode]
        row, folder = source['rows'][offset], source['directory']
        lidar = np.load(folder / row['files']['lidar'], allow_pickle=False)
        surface, fitted = estimate_surface(lidar, self.recordings.calibration['lidar'])
        rgb = read_camera_images(folder, row, self.recordings.image_size)
        return index, rgb, surface, fitted


def sample_split(dataset, eligible, count, rng):
    per_class = count // (len(GROUND_CLASSES) + 3)
    chosen = []
    for kind in GROUND_CLASSES:
        hits = eligible[dataset.arrays['class_counts'][eligible, dataset.kinds.index(kind)] > 0]
        chosen.extend(rng.choice(hits, min(per_class, len(hits)), replace=False))
    chosen = np.unique(chosen)
    remainder = np.setdiff1d(eligible, chosen)
    return np.sort(np.r_[chosen, rng.choice(remainder, min(count - len(chosen), len(remainder)), replace=False)])


@torch.no_grad()
def extract(dataset, native, indices, policy, projection, prior, args):
    projected, shared, truth, fitted_planes = [], [], [], 0
    loader = DataLoader(NativeInputs(native, indices), batch_size=args.batch_size, num_workers=args.workers,
                        pin_memory=args.device == 'cuda')
    start = time.monotonic()
    with dataset.reference_path.open('rb') as stream:
        for step, (ids, rgb, planes, fitted) in enumerate(loader):
            _, batch = next(cache_batches(dataset, ids.numpy(), args.device, len(ids)))
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
                context, _ = fused_batch(policy, batch, prior)
            features = projection(rgb.to(args.device, non_blocking=True), planes.to(args.device, non_blocking=True))
            projected.append(features.half().cpu())
            shared.append(context.half().cpu())
            fitted_planes += int(fitted.sum())
            truth.extend(dataset.references(ids.numpy(), stream))
            if step % 64 == 0:
                print(json.dumps({'projected':len(truth), 'total':len(indices), 'wall_s':round(time.monotonic()-start)}),flush=True)
    return torch.cat(projected), torch.cat(shared), truth, fitted_planes


@torch.no_grad()
def evaluate(head, projected, shared, references, args):
    head.eval()
    predicted = []
    for start in range(0, len(projected), args.batch_size):
        batch = slice(start,start+args.batch_size)
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device=='cuda'):
            outputs = head(projected[batch].to(args.device).float(),shared[batch].to(args.device).float())
        predicted.extend(head.vectors.decode({kind:value.float() for kind,value in outputs.items()},
                                             dict.fromkeys(head.kinds,min(CUTS))))
    return score(predicted, references, head.kinds)


def train(args):
    torch.manual_seed(61507)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    rng = np.random.default_rng(61507)
    dataset = CachedFrames(args.cache)
    checkpoint = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    source_report = json.loads(args.checkpoint.with_name('report.json').read_text())
    native = RecordedImages(dataset,checkpoint,args).recordings
    paths = dataset.manifest['routes']
    held_routes = rng.choice(len(paths), max(1,len(paths)//9), replace=False)
    replay = replay_indices(dataset, args.checkpoint.with_name('viewer-frames.jsonl'))
    eligible = np.setdiff1d(dataset.annotated_frames, replay)
    held = np.isin(dataset.arrays['route'][eligible],held_routes)
    fitting = sample_split(dataset,eligible[~held],args.frames,rng)
    monitor = sample_split(dataset,eligible[held],args.monitor_frames,rng)
    model = load_model(checkpoint).eval().requires_grad_(False).to(args.device)
    projection = GroundProjection(native.calibration).to(args.device)
    head = GroundedTrafficHead().to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0014, weight_decay=.0002)
    args.output.mkdir(exist_ok=True)
    atomic_json(args.output/'split.json', {'fitting_frames':fitting.tolist(),'monitor_frames':monitor.tolist(),
                                          'separate_monitor_routes':[paths[index]['route'] for index in sorted(held_routes)]})
    prior = checkpoint.get('use_odometry_prior',False)
    features, context, _, fit_planes = extract(dataset,native,fitting,model,projection,prior,args)
    monitor_features, monitor_context, labels, monitor_planes = extract(dataset,native,monitor,model,projection,prior,args)
    focus = [dataset.kinds.index(kind) for kind in head.kinds]
    shapes = head.vectors.shapes
    fit_cells, fit_points, fit_styles = (torch.as_tensor(dataset.arrays[name][fitting][:,focus]).to(args.device)
                                       for name in ('cells','points','styles'))
    best, history = -1., []
    for epoch in range(1,args.epochs+1):
        head.train()
        permutation = rng.permutation(len(fitting))
        sum_loss = 0.
        for start in range(0,len(fitting),args.batch_size):
            indices = permutation[start:start+args.batch_size]
            ground, shared = features[indices].to(args.device).float(), context[indices].to(args.device).float()
            cells, points, styles = fit_cells[indices], fit_points[indices], fit_styles[indices]
            if rng.random() < .5:
                ground = F.pixel_unshuffle(F.pixel_shuffle(ground,2).flip(-1),2)
                shared = shared.flip(-1)
                row, col = cells.div(SIZE[1],rounding_mode='floor'), cells.remainder(SIZE[1])
                cells = torch.where(cells >= 0, row * SIZE[1] + SIZE[1] - 1 - col, -1)
                points = points * points.new_tensor((1.,-1.))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(args.device,dtype=torch.bfloat16,enabled=args.device=='cuda'):
                output, marking = head(ground,shared,return_markings=True)
            output = {kind:value.float() for kind,value in output.items()}
            loss = traffic_loss(output,center_targets(cells),cells,points,head.kinds,shapes=shapes,geometries=GEOMETRIES,
                                strict_centers=True,balance_confidence=True,geometry_weight=15.,rank_centers=True,
                                neighboring_anchors=tuple(kind for kind in head.kinds if kind!='lane_divider'),
                                fine_geometry=('crosswalk','direction_arrow'),polygon_edges=('crosswalk',))
            loss = loss + .25 * style_loss(output,cells,styles,head.kinds,shapes=shapes)
            loss = loss + .3 * marking_region_loss(marking,cells,points,head.kinds,shapes,head.vectors.centers)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite grounded traffic loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),5.)
            optimizer.step()
            sum_loss += float(loss.detach())*len(indices)
        metrics,cuts = evaluate(head,monitor_features,monitor_context,labels,args)
        history.append({'epoch':epoch,'loss':sum_loss/len(fitting),'monitor':metrics,'thresholds':cuts})
        selection_metric = metrics['macro_f1']
        if selection_metric > best:
            best = selection_metric
            best_record = {'kinds':head.kinds,'state_dict':{k:v.detach().cpu() for k,v in head.state_dict().items()},
                           'thresholds':cuts,'epoch':epoch}
            torch.save(best_record,args.output/'grounded.pt')
        atomic_json(args.output/'training-progress.json',{'history':history})
        print(json.dumps({'epoch':epoch,'loss':history[-1]['loss'],'monitor_f1':selection_metric,
                          'classes':{k:v['f1'] for k,v in metrics['classes'].items()}}),flush=True)
    result = {'frames':len(fitting),'monitor_frames':len(monitor),'fitting_routes':int(len(np.unique(dataset.arrays['route'][fitting]))),
              'fit_surface_success':fit_planes,'monitor_surface_success':monitor_planes,'selected_epoch':best_record['epoch'],
              'source_map_epoch':source_report['map_epoch'],'history':history}
    atomic_json(args.output/'grounded-training.json',result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','cache','recordings','training-report','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--legacy-recordings',type=Path,nargs='*',default=[])
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--frames',type=int,default=8500)
    parser.add_argument('--monitor-frames',type=int,default=1100)
    parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--workers',type=int,default=8)
    train(parser.parse_args())
