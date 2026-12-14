"""Train a native-camera BEV traffic head on recorded Town15 sites in Docker."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from bev_vector_recordings import SITE_SCHEMA
from export_road_context import RoadContext
from traffic_vector_targets import TrafficTargets
from traffic_vectors import SIZE, SHAPES, TrafficProjection, TrafficVectorHead, targets_for, traffic_loss, vector_record
from train_bev import rows
from train_bev_vectors import MATCH_M, metrics


SCORE_CUTS = (.04, .06, .08, .10, .13, .16, .20, .25, .30, .40, .50, .60, .70, .80, .90)


@torch.no_grad()
def prepare(directories, stride, role, targets, map_hash, calibration, centers, *, original_split=None, temporal=False):
    tensors, references, routes = [], [], []
    projection = TrafficProjection(calibration)
    for directory in directories:
        manifest = json.loads((directory / 'manifest.json').read_text())
        samples = rows(directory / 'samples.jsonl')
        route = manifest['route']['id']
        valid_site = manifest.get('schema') == SITE_SCHEMA and manifest['site']['split'] == (original_split or role)
        valid_legacy = original_split == 'legacy' and manifest.get('arrived') and not manifest.get('collision_events')
        if (not (valid_site or valid_legacy) or manifest['status'] != 'complete'
                or (manifest.get('map_sha256') and manifest['map_sha256'] != map_hash)
                or not manifest['map'].endswith('/Town15') or manifest['calibration'] != calibration
                or len(samples) != manifest['samples']):
            raise ValueError(f'Incorrect or incomplete recording for {role}: {directory}')
        indices = list(range(0, len(samples), stride))
        counts = Counter()
        for first in range(0, len(indices), 12):
            batch = indices[first:first + 12]
            features = projection.recorded_features(directory, samples, batch, temporal).half()
            labels = [targets.features(samples, i) for i in batch]
            encoded = [targets_for(frame, centers) for frame in labels]
            for marks in labels:
                counts.update(kind for kind, _ in marks)
                references.append([vector_record(kind, points.tolist()) for kind, points in marks])
            tensors.append((features, *(torch.from_numpy(np.stack(values)) for values in zip(*encoded))))
        print(json.dumps({'split': role, 'route': route, 'frames': len(indices), 'labels': dict(counts)}), flush=True)
        routes.append(route)
    return TensorDataset(*(torch.cat(values) for values in zip(*tensors))), references, routes


def augment(features, heatmap, cells, offsets, translate=False):
    flip_x, flip_y = torch.randint(2, (2,)).tolist()
    if flip_x or flip_y:
        dimensions = [axis for enabled, axis in [(flip_x, -2), (flip_y, -1)] if enabled]
        features, heatmap = features.flip(dimensions), heatmap.flip(dimensions)
        x, y = cells.div(SIZE[1], rounding_mode='floor'), cells.remainder(SIZE[1])
        if flip_x:
            x = SIZE[0] - 1 - x
        if flip_y:
            y = SIZE[1] - 1 - y
        cells = torch.where(cells >= 0, x * SIZE[1] + y, -1)
        offsets = offsets * offsets.new_tensor([1 - 2 * flip_x, 1 - 2 * flip_y])
    if translate:
        dx, dy = torch.randint(-3, 4, (2,)).tolist()
        features, heatmap = (torch.roll(tensor, (dx,dy), dims=(-2,-1)) for tensor in (features, heatmap))
        for tensor in (features, heatmap):
            if dx > 0:
                tensor[..., :dx, :] = 0
            elif dx < 0:
                tensor[..., dx:, :] = 0
            if dy > 0:
                tensor[..., :dy] = 0
            elif dy < 0:
                tensor[..., dy:] = 0
        x, y = cells.div(SIZE[1],rounding_mode='floor')+dx, cells.remainder(SIZE[1])+dy
        inside = (cells >= 0) & (x >= 0) & (x < SIZE[0]) & (y >= 0) & (y < SIZE[1])
        cells = torch.where(inside, x*SIZE[1]+y, -1)
    gain = torch.empty(len(features), 1, 1, 1).uniform_(.80, 1.20)
    return (features * gain).clamp(0, 1), heatmap, cells, offsets


@torch.no_grad()
def validate(head, loader, references, included):
    head.eval()
    estimates = []
    for features, *_ in loader:
        estimates.extend(head.decode(head(features.float()), dict.fromkeys(included, min(SCORE_CUTS))))
    scores, thresholds = metrics(estimates, references, kinds=included, score_cuts=SCORE_CUTS)
    selected = {kind: thresholds[kind] for kind in included if scores[kind]['targets'] and scores[kind]['matched']}
    return scores, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--train', type=Path, nargs='+', required=True)
    parser.add_argument('--validation', type=Path, nargs='+', required=True)
    parser.add_argument('--extra-validation', type=Path, nargs='+', default=[],
                        help='Additional held-out sites from the original training split')
    parser.add_argument('--kinds', nargs='+', choices=SHAPES, default=list(SHAPES))
    parser.add_argument('--legacy', type=Path, nargs='+', default=[])
    parser.add_argument('--temporal', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--stride', type=int, default=2)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    if min(args.epochs, args.stride, args.threads) < 1 or args.output.exists():
        parser.error('Use positive training settings and a new output directory')
    torch.manual_seed(20261202)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    context = RoadContext(args.map.read_text())
    targets = TrafficTargets(context)
    calibration = json.loads((args.train[0] / 'manifest.json').read_text())['calibration']
    head = TrafficVectorHead(args.temporal)
    args.output.mkdir(parents=True)
    started = monotonic()
    training, train_refs, train_routes = prepare(args.train, args.stride, 'train', targets,
        context.map_sha256, calibration, head.centers.numpy(), temporal=args.temporal)
    if args.legacy:
        legacy, refs, routes = prepare(args.legacy, max(4,args.stride), 'train', targets,
            context.map_sha256, calibration, head.centers.numpy(), original_split='legacy', temporal=args.temporal)
        training = TensorDataset(*(torch.cat((a,b)) for a,b in zip(training.tensors,legacy.tensors)))
        train_refs.extend(refs)
        train_routes.extend(routes)
    validation, valid_refs, valid_routes = prepare(args.validation, 1, 'validation', targets,
        context.map_sha256, calibration, head.centers.numpy(), temporal=args.temporal)
    if args.extra_validation:
        extra, refs, routes = prepare(args.extra_validation, 1, 'validation', targets,
            context.map_sha256, calibration, head.centers.numpy(), original_split='train', temporal=args.temporal)
        validation = TensorDataset(*(torch.cat((a,b)) for a,b in zip(validation.tensors,extra.tensors)))
        valid_refs.extend(refs)
        valid_routes.extend(routes)
    if set(train_routes) & set(valid_routes):
        raise ValueError('Use disjoint training and validation routes')
    train_counts = Counter(f['kind'] for obs in train_refs for f in obs)
    valid_counts = Counter(f['kind'] for obs in valid_refs for f in obs)
    included = tuple(kind for kind in SHAPES if kind in args.kinds and train_counts[kind])
    print(f'Prepared {len(training)} training and {len(validation)} validation frames in {monotonic()-started:.1f} s',
          flush=True)
    train_loader = DataLoader(training, batch_size=24, shuffle=True)
    valid_loader = DataLoader(validation, batch_size=24)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0015, weight_decay=.0003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00015)
    report = {'schema': 'town15-traffic-vector-training/v1', 'train_routes': train_routes,
              'validation_routes': valid_routes, 'train_observations': len(training),
              'validation_observations': len(validation), 'train_labels': dict(train_counts),
              'validation_labels': dict(valid_counts), 'match_distance_m': MATCH_M,
              'temporal': args.temporal, 'epochs': []}
    best = -1.
    for epoch in range(1, args.epochs + 1):
        started = monotonic()
        head.train()
        total = 0.
        for features, heatmap, cells, offsets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            features, heatmap, cells, offsets = augment(features.float(), heatmap, cells, offsets, args.temporal)
            loss = traffic_loss(head(features), heatmap, cells, offsets, included)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(features)
        scheduler.step()
        entry = {'epoch': epoch, 'train_loss': total / len(training)}
        if epoch in (1, args.epochs) or epoch % 3 == 0:
            scores, thresholds = validate(head, valid_loader, valid_refs, included)
            supported = [stat['f1'] for stat in scores.values() if stat['targets']]
            rating = sum(supported) / max(1, len(supported))
            entry.update(validation=scores, thresholds=thresholds, macro_f1=rating)
            if rating > best:
                best = rating
                report['best_epoch'] = epoch
                temporary = args.output / 'policy.tmp'
                torch.save({'schema': 'town15-traffic-vector-head/v1', 'state_dict': head.state_dict(),
                            'calibration': calibration, 'thresholds': thresholds, 'epoch': epoch,
                            'validation': scores, 'trained_routes': train_routes,
                            'validation_routes': valid_routes, 'map_sha256': context.map_sha256,
                            'temporal': args.temporal}, temporary)
                temporary.replace(args.output / 'policy.pt')
        entry['seconds'] = round(monotonic() - started, 2)
        print(json.dumps(entry), flush=True)
        report['epochs'].append(entry)
        temporary = args.output / 'training.tmp'
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(args.output / 'training.json')


if __name__ == '__main__':
    main()
