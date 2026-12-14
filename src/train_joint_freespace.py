"""Fine-tune Town15 temporal BEV with both geometry and observed free space."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from export_road_context import RoadContext
from freespace_head import CLASSES, OCCUPIED, FreespaceHead, freespace_loss
from freespace_targets import FreespaceTargets
from town15_fit_cache import atomic_json
from train_freespace import LabelledFrames, accumulate, summarize
from train_town15_delivery import save
from train_town15_full_fit import CachedFrames, RecordedImages, configure_model, evaluate, fused_batch, train_batch


SPATIAL_PREFIXES = ('image.', 'camera_lift.', 'fuse.')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def load_labels(recorded, target, indices, args):
    loader = DataLoader(LabelledFrames(recorded, indices, target), batch_size=args.batch_size, num_workers=args.workers)
    rows, states, roads, support = (torch.cat(column) for column in zip(*loader, strict=True))
    if not np.array_equal(rows.numpy(), indices) or not support.any():
        raise ValueError('Expected labels in the frozen split order with valid ground observations')
    return states, roads


@torch.inference_mode()
def grid_report(dataset, model, head, indices, labels, prior, args):
    head.eval()
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    tallies = np.zeros((1, 2), dtype=np.int64)
    for start in range(0, len(indices), args.batch_size):
        selection = slice(start, start + args.batch_size)
        states, roads = (part[selection].to(args.device) for part in labels)
        batch = dataset.batch(indices[selection], args.device)
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            logits, road_logits = head(*fused_batch(model, batch, prior))
        counts, stats = accumulate(logits, road_logits, states, roads)
        confusion += counts
        tallies += stats
    return summarize(confusion, tallies)


def train(args):
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(18429)
    rng = np.random.default_rng(18429)
    dataset = CachedFrames(args.cache)
    base = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    original_head = torch.load(args.head, map_location='cpu', weights_only=True)
    if digest(args.checkpoint) != original_head['base_sha256']:
        raise ValueError('The initial free-space head and policy do not match')
    if digest(args.cache_policy) != dataset.manifest['checkpoint_sha256']:
        raise ValueError('The published cache provenance does not match the original spatial policy')
    cache_state = torch.load(args.cache_policy, map_location='cpu', weights_only=True)['state_dict']
    base_state = base['state_dict']
    keys = {key for key in base_state if key.startswith(SPATIAL_PREFIXES)}
    if (not keys or keys != {key for key in cache_state if key.startswith(SPATIAL_PREFIXES)}
            or any(not torch.equal(base_state[key], cache_state[key]) for key in keys)):
        raise ValueError('The warm-start spatial encoder differs from the cached features')
    del cache_state
    if not base.get('temporal_fusion'):
        raise ValueError('The shared model must support learned temporal fusion')
    split = json.loads(args.split.read_text())
    fit, verification = (np.asarray(split[key], dtype=int) for key in ('train_indices', 'validation_indices'))
    for part in (fit, verification):
        if (len(part) == 0 or np.any(part < 0) or np.any(part >= dataset.frames)
                or len(part) != len(np.unique(part)) or not dataset.arrays['annotated'][part].all()):
            raise ValueError('The frozen split contains invalid or repeated frames')
    if np.intersect1d(dataset.arrays['route'][fit], dataset.arrays['route'][verification]).size:
        raise ValueError('The frozen joint-training split shares routes with validation')
    recorded = RecordedImages(dataset, base, args).recordings
    context = RoadContext(args.map.read_text())
    coverage = json.loads(args.coverage.read_text())
    if context.map_sha256 != coverage['map_sha256'] or context.map_sha256 != dataset.manifest['map_sha256']:
        raise ValueError('Expected the audited coverage and labels for the same Town15 map')
    labeler = FreespaceTargets(context, coverage)
    args.output.mkdir()
    atomic_json(args.output/'split.json', split)
    print(json.dumps({'training_frames':len(fit), 'validation_frames':len(verification),
                      'spatial_encoder':'frozen_verified_cache', 'classes':dataset.kinds}), flush=True)
    train_labels = load_labels(recorded, labeler, fit, args)
    valid_labels = load_labels(recorded, labeler, verification, args)
    counts = torch.bincount(train_labels[0].flatten().long(), minlength=len(CLASSES))
    if not (counts > 0).all():
        raise ValueError('The training labels must cover every free-space class')
    weights = (counts.max()/counts).sqrt().to(args.device).float()
    weights[OCCUPIED] *= 1.2
    models = configure_model(base, args.device)
    model, vector_head, graph_head = models
    head = FreespaceHead.from_checkpoint(original_head).to(args.device)
    prior = base.get('use_odometry_prior', False)
    thresholds = {kind:base['traffic_vectors']['thresholds'][kind] for kind in dataset.kinds}
    optimizer = torch.optim.AdamW([
        {'params':[p for p in model.parameters() if p.requires_grad], 'lr':.00012},
        {'params':vector_head.parameters(), 'lr':.00012},
        {'params':graph_head.parameters(), 'lr':.00008},
        {'params':head.parameters(), 'lr':.0003},
    ], weight_decay=.0001)
    parameters = [p for group in optimizer.param_groups for p in group['params']]
    report = {'frames':len(fit), 'validation_frames':len(verification), 'thresholds':thresholds,
              'label_counts':dict(zip(CLASSES, counts.tolist())),
              'free_space_loss_weight':args.free_space_weight, 'history':[]}
    best = float('-inf')
    for epoch in range(args.epochs + 1):
        log = {'epoch':epoch}
        if epoch:
            for module in (*models, head):
                module.train()
            order = rng.permutation(len(fit))
            total = np.zeros(2)
            start_time = time.monotonic()
            for step, start in enumerate(range(0, len(order), args.batch_size)):
                subset = order[start:start + args.batch_size]
                batch = dataset.batch(fit[subset], args.device)
                states, roads = (part[subset].to(args.device) for part in train_labels)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
                    features = fused_batch(model, batch, prior)
                    geometry = train_batch(batch, *models, dataset, prior, features=features,
                                           marking_semantics=vector_head.marking_semantics is not None)
                    logits, road_logits = head(*features)
                space = freespace_loss(logits, road_logits, states.long(), roads, weights)
                loss = geometry + args.free_space_weight * space
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite joint training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 5.)
                optimizer.step()
                total += np.asarray([float(geometry.detach()), float(space.detach())]) * len(subset)
                if step % 64 == 0:
                    print(json.dumps({'epoch':epoch, 'trained_frames':start + len(subset),
                                      'seconds':round(time.monotonic() - start_time, 1)}), flush=True)
            log['loss'] = dict(zip(('geometry_and_driving', 'freespace'), (total / len(fit)).tolist()))
        scene = evaluate(dataset, models, verification, thresholds, args, prior, calibrate=False)
        grid = grid_report(dataset, model, head, verification, valid_labels, prior, args)
        log.update(scene=scene, freespace=grid)
        report['history'].append(log)
        free, occupied = (grid['classes'][kind]['iou'] for kind in ('free', 'occupied'))
        map_f1 = scene['map']['macro_f1']
        graph_f1 = scene['directed_lane_graph']['successor_f1'] or 0.
        score = .35 * free + .35 * occupied + .25 * map_f1 + .05 * graph_f1
        if epoch and score > best:
            best = score
            report['selected_epoch'] = epoch
            policy_path = args.output/'policy.pt'
            empty = SimpleNamespace(routes=[])
            save(policy_path, model, vector_head, base['traffic_vectors']['heads'][0], base,
                 base['epoch'] + epoch, empty, empty, graph_head,
                 use_odometry_prior=prior, element_thresholds=base['traffic_vectors']['thresholds'])
            record = {**original_head, 'epoch':original_head['epoch'] + epoch, 'base_sha256':digest(policy_path),
                      'state_dict':{key:value.detach().cpu() for key, value in head.state_dict().items()}}
            torch.save(record, args.output/'freespace.tmp')
            (args.output/'freespace.tmp').replace(args.output/'freespace.pt')
        atomic_json(args.output/'report.json', report)
        print(json.dumps({'completed_epoch':epoch, 'map_f1':map_f1, 'successor_f1':graph_f1,
                          'free_iou':free, 'occupied_iou':occupied, 'occupied_as_free':grid['occupied_predicted_free'],
                          'selected_epoch':report.get('selected_epoch')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'head', 'split', 'cache', 'cache-policy', 'recordings', 'training-report', 'map',
                 'coverage', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--legacy-recordings', nargs='*', type=Path, default=[])
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=48)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--free-space-weight', type=float, default=.8)
    options = parser.parse_args()
    if (min(options.epochs, options.batch_size) < 1 or options.workers < 0
            or not np.isfinite(options.free_space_weight) or options.free_space_weight <= 0):
        parser.error('Expected positive epoch, batch size and free-space loss weight')
    train(options)
