"""Refine crosswalk confidence with camera-verified background and a spatially separate validation split."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from shapely import contains_xy
from shapely.geometry import Polygon
import torch
from torch.nn import functional as F

from grounded_traffic import GroundedTrafficHead
from prepare_town15_crosswalk_negatives import transform_xy
from refine_town15_perception import score
from town15_fit_cache import atomic_json
from traffic_vectors import CELL, ORIGIN, SIZE
from train_town15_reviewed_perception import KINDS, MONITOR_ROUTES, blocks, feature_batch, prepare


KIND = 'crosswalk'
INDEX = KINDS.index(KIND)
CUTS = (.50, .60, .70, .80, .85, .90, .93, .95, .97, .98, .99)


def load_review(args, manifest):
    decisions = json.loads((args.review / 'review-decisions.json').read_text())
    sources = [json.loads((args.review / name / 'candidates.json').read_text()) for name in ('review', 'road-review')]
    if {record['map_sha256'] for record in sources} != {manifest['map_sha256']}:
        raise ValueError('Negative review uses a different map')
    candidates = {item['id']: item for source in sources for item in source['candidates']}
    accepted, rejected = set(decisions['accepted']), set(decisions['rejected'])
    if accepted & rejected or accepted | rejected != candidates.keys():
        raise ValueError('Every candidate must have exactly one review decision')
    reviewed = [candidates[key] for key in sorted(accepted)]
    if {item['route'] for item in reviewed} != {item['route'] for item in manifest['routes']}:
        raise ValueError('Expected manually accepted examples on all 26 routes')
    monitors = [Polygon(item['world_polygon_m']) for item in reviewed if item['route'][-2:] in MONITOR_ROUTES]
    result, excluded = [], []
    for item in reviewed:
        validation = item['route'][-2:] in MONITOR_ROUTES
        shape = Polygon(item['world_polygon_m'])
        if not shape.is_valid or shape.is_empty:
            raise ValueError(f'Invalid approved footprint {item["id"]}')
        if not validation and any(shape.distance(other) < 2. for other in monitors):
            excluded.append(item['id'])
        else:
            result.append({**item, 'split': 'validation' if validation else 'fit'})
    return result, excluded


def make_masks(args, manifest, head, marks):
    spans = defaultdict(list)
    for item in marks:
        spans[item['route']].append(item)
    shape = (manifest['frames'], *SIZE)
    hard, direct = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    centers = head.vectors.centers.detach().cpu().numpy()
    asset_cache = np.load(args.features / 'ground.npy', mmap_mode='r')
    support = {}
    for route in manifest['routes']:
        folder = args.collection / 'captures/train' / route['route']
        records = list(map(json.loads, (folder / 'samples.jsonl').read_text().splitlines()))
        index = {row['frame']: i for i, row in enumerate(records)}
        for item in spans[route['route']]:
            source = index[item['frame']]
            if records[source]['files'].get(item['camera']) is None:
                raise ValueError(f'Camera evidence missing for {item["id"]}')
            initial = records[source]['label_pose']
            pts = np.asarray(initial['xyz_m'])
            count = 0
            for local in range(max(0, source - 12), min(len(records), source + 13)):
                pose = records[local]['label_pose']
                delta = pose['yaw_rad'] - initial['yaw_rad']
                if (np.linalg.norm(np.asarray(pose['xyz_m']) - pts) > 1.8
                        or abs(math.atan2(math.sin(delta), math.cos(delta))) > math.radians(12)):
                    continue
                world_xy = transform_xy(item['world_polygon_m'], pose, inverse=True)
                polygon = Polygon(world_xy)
                offset = route['start'] + local
                inside = contains_xy(polygon, centers[..., 0], centers[..., 1])
                visible = asset_cache[offset, 20:].max(axis=0) > .5
                measured = inside & visible
                if measured.any():
                    count += 1
                    hard[offset] |= measured
                    if local == source:
                        direct[offset] |= measured
            support[item['id']] = count
    return hard, direct, support


def inputs(args, source):
    manifest = json.loads((args.features / 'manifest.json').read_text())
    if source['map_sha256'] != manifest['map_sha256']:
        raise ValueError('Feature cache and source checkpoint have different Town15 releases')
    head = GroundedTrafficHead.from_checkpoint(source).eval()
    labels, known, cells, _, route_ids, _ = prepare(args, head, manifest)
    labels = [[item for item in row if item['kind'] == KIND] for row in labels]
    known = np.ascontiguousarray(known[:, INDEX])
    cells = np.ascontiguousarray(cells[:, INDEX])
    marks, spatially_excluded = load_review(args, manifest)
    hard, direct, support = make_masks(args, manifest, head, marks)
    reserve = np.isin([route[-2:] for route in route_ids], MONITOR_ROUTES)
    positive = (cells >= 0).any(1)
    supervised = positive | hard.any(axis=(1, 2))
    fit = np.flatnonzero(supervised & ~reserve)
    validation = np.flatnonzero(supervised & reserve)
    val_positive = sum(len(labels[i]) for i in validation)
    val_negative = int(direct[validation].any(axis=(1, 2)).sum())
    if not (len(fit) and val_positive and val_negative):
        raise ValueError('Both fitting and validation require verified crosswalk supervision')
    assets = [np.load(args.features / filename, mmap_mode='r') for filename in ('ground.npy', 'shared.npy')]
    metadata = {'frames': manifest['frames'], 'verified_regions': len(marks) + len(spatially_excluded),
                'negative_regions_with_visible_support': sum(count > 0 for count in support.values()),
                'negative_seeds_used_by_split': Counter(item['split'] for item in marks if support[item['id']]),
                'regions_excluded_near_validation': spatially_excluded, 'propagation': 'within 12 frames, 1.8 metres and 12° yaw',
                'fitting_frames': len(fit), 'validation_frames': len(validation), 'validation_direct_negative_frames': val_negative,
                'validation_positive_labels': val_positive, 'validation_routes': sorted(set(route_ids[validation].tolist())),
                'fitting_routes': sorted(set(route_ids[fit].tolist())),
                'validation_hard_negative_frames': int(hard[validation].any(axis=(1, 2)).sum()),
                'fit_hard_negative_frames': int(hard[fit].any(axis=(1, 2)).sum()),
                'review_regions': [{**item, 'supported_frames': support[item['id']]} for item in marks]}
    return SimpleNamespace(cells=cells, labels=labels, known=known, hard=hard, direct=direct, fit=fit,
                           validation=validation, assets=assets, metadata=metadata)


def decode(head, evidence, context):
    after = head(evidence, context)[KIND].float()
    return head.vectors.decode({KIND: after}, {KIND: min(CUTS)}, include_cells=True)


def in_mask(prediction, mask):
    if mask[tuple(prediction['cell'])]:
        return True
    center = np.asarray(prediction['points'][:-1]).mean(0)
    x, y = np.floor((center - ORIGIN) / CELL).astype(int)
    return bool(0 <= x < SIZE[0] and 0 <= y < SIZE[1] and mask[x, y])


@torch.inference_mode()
def evaluate(head, data, args):
    output = []
    for ids in blocks(data.validation, args.batch_size):
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            output.extend(decode(head, *feature_batch(*data.assets, ids, args.device)))
    labels = [data.labels[index] for index in data.validation]
    verified = []
    for index, row in zip(data.validation, output, strict=True):
        verified.append([(item, in_mask(item, data.known[index]), in_mask(item, data.hard[index]),
                          in_mask(item, data.direct[index])) for item in row])
    evaluations = {}
    for cut in CUTS:
        retained = [[item for item, local, hard, _ in row if (local or hard) and item['score'] >= cut]
                    for row in verified]
        metrics = score(retained, labels, (KIND,), thresholds={KIND: cut})[0]['classes'][KIND]
        metrics['verified_negative_detections'] = sum(hard and item['score'] >= cut
                                                     for row in verified for item, _, hard, _ in row)
        metrics['direct_negative_detections'] = sum(direct and item['score'] >= cut
                                                    for row in verified for item, _, _, direct in row)
        metrics['frames_with_direct_negative_detection'] = sum(
            any(direct and item['score'] >= cut for item, _, _, direct in row) for row in verified)
        metrics['all_detections'] = sum(item['score'] >= cut for row in verified for item, *_ in row)
        evaluations[cut] = metrics
    return evaluations


def weighted_negative(logits, known):
    values = (F.softplus(logits) * known).flatten(1).topk(16, dim=1).values
    return values.sum() / (values > 0).sum().clamp_min(1)


def fit_epoch(head, optimizer, data, rng, args):
    hits = data.fit[(data.cells[data.fit] >= 0).any(1)]
    positives = rng.choice(hits, min(len(hits), len(data.fit) // 3), replace=True)
    order = rng.permutation(np.r_[data.fit, positives])
    total = 0.
    for ids in blocks(order, args.batch_size):
        anchors = torch.from_numpy(data.cells[ids]).to(args.device)
        evidence, context = feature_batch(*data.assets, ids, args.device)
        local = torch.from_numpy(data.known[ids]).to(args.device) & (evidence[:, 20:].amax(1) > .5)
        hard = torch.from_numpy(data.hard[ids]).to(args.device)
        positive = torch.zeros((len(ids), SIZE[0] * SIZE[1]), device=args.device)
        positive.scatter_add_(1, anchors.long().clamp_min(0), (anchors >= 0).float())
        positive = positive.unflatten(1, SIZE)
        safe = F.max_pool2d(positive[:, None], 3, 1, 1)[:, 0] == 0
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            logits = head(evidence, context)[KIND][:, 0].float()
        fit_positive = (F.softplus(-logits) * positive).sum() / positive.sum().clamp_min(1)
        fit_background = weighted_negative(logits, safe & hard)
        fit_local = weighted_negative(logits, safe & local & ~hard)
        loss = fit_positive + 1.7 * fit_background + .35 * fit_local
        if not torch.isfinite(loss):
            raise ValueError('Non-finite crosswalk confidence loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.vectors.refiners[KIND].parameters(), 5.)
        optimizer.step()
        total += float(loss.detach()) * len(ids)
    return total / len(order)


def train(args):
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.manual_seed(15197)
    args.output.mkdir(exist_ok=False)
    source = torch.load(args.source, map_location='cpu', weights_only=True)
    data = inputs(args, source)
    atomic_json(args.output / 'label-provenance.json', data.metadata)
    print(json.dumps({key: value for key, value in data.metadata.items() if key != 'review_regions'}), flush=True)
    if args.preflight:
        return
    head = GroundedTrafficHead(source['kinds'], refinement_kinds=(KIND,)).eval()
    incompatible = head.load_state_dict(source['state_dict'], strict=False)
    if incompatible.unexpected_keys or not incompatible.missing_keys or any(
            not key.startswith('vectors.refiners.crosswalk.') for key in incompatible.missing_keys):
        raise ValueError(f'Unexpected change to the crosswalk head: {incompatible}')
    head = head.requires_grad_(False).to(args.device)
    trainable = head.vectors.refiners[KIND].requires_grad_(True)
    optimizer = torch.optim.AdamW(trainable.parameters(), lr=.0015, weight_decay=.0002)
    rng = np.random.default_rng(15197)
    initial = evaluate(head, data, args)
    fixed_cut = float(source['thresholds'][KIND])
    if fixed_cut not in CUTS:
        raise ValueError('The published threshold must be in the validation sweep')
    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        loss = fit_epoch(head, optimizer, data, rng, args)
        evaluated = evaluate(head, data, args)
        def rank(threshold):
            row = evaluated[threshold]
            return (row['f1'] + .15 * row['recall'], -row['direct_negative_detections'], -abs(threshold - fixed_cut))
        cut = max(evaluated, key=rank)
        if best is None or rank(cut) > best['rank']:
            best = {'rank': rank(cut), 'epoch': epoch, 'threshold': cut, 'scores': evaluated,
                    'weights': {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}}
        summary = {'epoch': epoch, 'loss': loss, 'selected_cutoff': cut,
                   'operating_point': evaluated[cut], 'fixed_point': evaluated[fixed_cut]}
        history.append(summary)
        atomic_json(args.output / 'progress.json', {'before': initial[fixed_cut], 'history': history})
        print(json.dumps(summary), flush=True)
    for key, value in source['state_dict'].items():
        if not torch.equal(value, best['weights'][key]):
            raise ValueError(f'Frozen weight changed: {key}')
    for name, value in best['weights'].items():
        if name.startswith('vectors.refiners.crosswalk.1.') and torch.count_nonzero(value[1:]):
            raise ValueError('Crosswalk geometry changed in a confidence-only fit')
    result = {**source, 'state_dict': best['weights'], 'refinement_kinds': (KIND,),
              'thresholds': {**source['thresholds'], KIND: best['threshold']},
              'crosswalk_negative_epoch': best['epoch']}
    tmp = args.output / 'crosswalk-head.partial'
    torch.save(result, tmp)
    torch.load(tmp, map_location='cpu', weights_only=True)
    tmp.replace(args.output / 'crosswalk-head.pt')
    atomic_json(args.output / 'validation.json', {'before_fixed_threshold': fixed_cut,
                'after_operating_threshold': best['threshold'], 'before': initial[fixed_cut],
                'after_fixed': best['scores'][fixed_cut], 'after': best['scores'][best['threshold']],
                'selected_epoch': best['epoch'], 'history': history, 'before_sweep': initial, 'after_sweep': best['scores']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for parameter in ('collection', 'map', 'features', 'review', 'source', 'output'):
        parser.add_argument('--' + parameter, type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--epochs', type=int, default=14)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--preflight', action='store_true')
    train(parser.parse_args())
