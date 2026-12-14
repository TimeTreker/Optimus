"""Train crosswalk shape and score in separate stages on audited Town15 captures."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from shapely.geometry import Polygon, box
import torch
from torch.nn import functional as F

from bev_policy import CAMERAS, X_RANGE, Y_RANGE
from bev_vector_targets import parts, polygon_points
from diagnose_town15_crosswalk_misses import geometry_counts
from export_road_context import RoadContext
from grounded_traffic import GroundedTrafficHead
from prepare_town15_crosswalk_negatives import transform_xy
from project_road_camera import camera_projection, transform
from semantic_vectors import test_point_orders
from town15_fit_cache import atomic_json
from traffic_vectors import CELL, MAX_OFFSET_M, SIZE, targets_for, vector_record
from train_town15_crosswalk_negatives import KIND, evaluate, fit_epoch, load_review, make_masks
from train_town15_reviewed_perception import LOCAL_RADIUS_M, MONITOR_ROUTES, blocks, feature_batch


WINDOW = box(X_RANGE[0], Y_RANGE[0], X_RANGE[1], Y_RANGE[1])


def accepted_instances(args, context):
    base = json.loads((args.collection / 'verified-elements.json').read_text())
    review = json.loads((args.positives / 'candidates.json').read_text())
    decisions = json.loads((args.positives / 'decisions.json').read_text())
    if {base['map_sha256'], review['map_sha256']} != {context.map_sha256}:
        raise ValueError('Positive review map fingerprint differs')
    states = {item['id']: item for item in review['candidates']}
    accepted, unknown = decisions['accepted_shot_index'], decisions['unverified']
    if accepted.keys() & unknown.keys() or accepted.keys() | unknown.keys() != states.keys():
        raise ValueError('Every proposed crosswalk needs a review decision')
    prior = {item['id']: item for item in base['physical_observations'] if item['kind'] == KIND}
    if prior.keys() & accepted.keys():
        raise ValueError('New instances overlap existing verified labels')
    origins = {**prior, **{key: states[key]['shots'][index] for key, index in accepted.items()}}
    world = {item['id']: item['world'] for item in context.objects if item['kind'] == KIND and item['world'] is not None}
    return origins, {key: world[key] for key in origins}, [world[key][:, :2].mean(0) for key in unknown], accepted


def visible(row, rig, shape, z):
    pose = row['label_pose']
    ego = transform(pose['xyz_m'], yaw_deg=math.degrees(pose['yaw_rad']),
                    pitch_deg=pose['pitch_deg'], roll_deg=pose['roll_deg'])
    footprint = np.asarray(shape.exterior.coords)
    world = np.column_stack((transform_xy(footprint, pose), np.full(len(footprint), z)))
    for camera in CAMERAS:
        projected = camera_projection(ego, {}, rig[camera], [(world, {'geometry': 'Polygon'})])
        width, height = projected['image_size_px']
        image = box(2, 2, width - 2, height - 2)
        for entry in projected['features']:
            if len(entry['points_px']) < 3:
                continue
            outline = Polygon(entry['points_px']).buffer(0)
            if outline.intersection(image).area >= max(60., .20 * outline.area):
                return True
    return False


def labels_in_frame(row, rig, candidates, size):
    pose = row['label_pose']
    labels = []
    for identifier, world in candidates.items():
        local = transform_xy(world[:, :2], pose, inverse=True)
        elevation = world[:, 2].mean()
        if abs(elevation - pose['xyz_m'][2]) > 3.5 or np.linalg.norm(local.mean(axis=0)) > 35.:
            continue
        original = Polygon(local).buffer(0)
        for part in parts(original.intersection(WINDOW), 'Polygon'):
            if part.area < .4 or not visible(row, rig, part, elevation):
                continue
            points = polygon_points(part, size).round(3).tolist()
            labels.append({**vector_record(KIND, points, shape_type='Polygon'), 'id': identifier,
                           'partial_bev': part.area < original.area - .05})
    return labels


def load_data(args, source, head):
    cache = json.loads((args.features / 'manifest.json').read_text())
    context = RoadContext(args.map.read_text())
    if {source['map_sha256'], cache['map_sha256']} != {context.map_sha256}:
        raise ValueError('The feature cache, weights and map must use the same release')
    manifests = args.collection / 'captures/train'
    origins, world, uncertain, added = accepted_instances(args, context)
    seed = [Polygon(world[k][:, :2]).buffer(0) for k, item in origins.items()
            if item['route'][-2:] in MONITOR_ROUTES]
    validation_ids = {key for key, xyz in world.items() if any(
        Polygon(xyz[:, :2]).buffer(0).distance(shape) <= 10. for shape in seed)}
    if not validation_ids or validation_ids == world.keys():
        raise ValueError('The positive split needs distinct crossing instances')
    fit_world = {key: xyz for key, xyz in world.items() if key not in validation_ids}
    val_world = {key: xyz for key, xyz in world.items() if key in validation_ids}
    val_centers = np.stack([xyz[:, :2].mean(0) for xyz in val_world.values()])
    negative_regions, excluded = load_review(SimpleNamespace(review=args.negative_review), cache)
    hard, direct, _ = make_masks(args, cache, head, negative_regions)
    centers = head.vectors.centers.detach().cpu().numpy()
    shape = head.vectors.shapes[KIND]
    labels, cells, offsets, known, fit, validation = [], [], [], [], [], []
    for route in cache['routes']:
        folder = manifests / route['route']
        meta = json.loads((folder / 'manifest.json').read_text())
        rows = list(map(json.loads, (folder / 'samples.jsonl').read_text().splitlines()))
        if len(labels) != route['start'] or len(rows) != route['frames'] or meta['route']['coverage_split'] != 'train':
            raise ValueError(f'Sample order mismatch in {folder}')
        reserve = route['route'][-2:] in MONITOR_ROUTES
        for row in rows:
            index = len(labels)
            near_validation = np.linalg.norm(val_centers - row['label_pose']['xyz_m'][:2], axis=1).min() <= 25.
            eligible = val_world if reserve else {} if near_validation else fit_world
            frame = labels_in_frame(row, meta['calibration'], eligible, shape)
            features = [(KIND, np.asarray(item['points'][:-1])) for item in frame]
            _, grid, coords = targets_for(features, centers, shapes={KIND: shape})
            neighborhood = np.zeros(SIZE, dtype=bool)
            for _, outline in features:
                neighborhood |= np.square(centers - outline.mean(0)).sum(-1) <= LOCAL_RADIUS_M**2
            if frame:
                for point in uncertain:
                    local = transform_xy(point, row['label_pose'], inverse=True)
                    neighborhood &= np.square(centers - local).sum(-1) > LOCAL_RADIUS_M**2
            labels.append(frame)
            cells.append(grid[0])
            offsets.append(coords[0])
            known.append(neighborhood)
            if frame or hard[index].any():
                if reserve:
                    validation.append(index)
                elif not near_validation:
                    fit.append(index)
    if len(labels) != cache['frames']:
        raise ValueError('Label and cache sample totals differ')
    def summarize(ids):
        targets = [label for index in ids for label in labels[index]]
        return {'frames': len(ids), 'positive_frames': sum(bool(labels[index]) for index in ids),
                'crosswalk_instances': sorted({item['id'] for item in targets}),
                'targets': len(targets), 'clipped_targets': sum(item['partial_bev'] for item in targets),
                'hard_negative_frames': int(hard[ids].any(axis=(1, 2)).sum()),
                'direct_negative_frames': int(direct[ids].any(axis=(1, 2)).sum())}
    fit, validation = np.asarray(fit), np.asarray(validation)
    metadata = {'prior_instances': len(world) - len(added), 'new_instances': sorted(added), 'unverified': len(uncertain),
                'fitting': summarize(fit), 'validation': summarize(validation),
                'physically_shared_target_ids': sorted(set(summarize(fit)['crosswalk_instances']) &
                                                       set(summarize(validation)['crosswalk_instances'])),
                'negative_regions_excluded': excluded, 'sampled_routes': len(cache['routes']),
                'minimum_validation_buffer_m': 25}
    if (not metadata['fitting']['targets'] or not metadata['validation']['targets']
            or not metadata['validation']['direct_negative_frames'] or metadata['physically_shared_target_ids']):
        raise ValueError(f'Inadequate positive or negative validation split: {metadata}')
    assets = [np.load(args.features / name, mmap_mode='r') for name in ('ground.npy', 'shared.npy')]
    return SimpleNamespace(labels=labels, cells=np.stack(cells), offsets=np.stack(offsets), known=np.stack(known),
                           hard=hard, direct=direct, fit=fit, validation=validation, assets=assets,
                           metadata=metadata)


def geometry_loss(raw, anchors, offsets):
    batch, target = torch.where(anchors >= 0)
    addresses = anchors[batch, target].long()
    delta = addresses.new_tensor([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])
    rows = addresses[:, None].div(SIZE[1], rounding_mode='floor') + delta[:, 0]
    cols = addresses[:, None].remainder(SIZE[1]) + delta[:, 1]
    source, neighbor = torch.where((rows >= 0) & (rows < SIZE[0]) & (cols >= 0) & (cols < SIZE[1]))
    address = rows[source, neighbor] * SIZE[1] + cols[source, neighbor]
    prediction = raw[:, 1:].flatten(2)[batch[source], :, address].float().reshape(-1, 8, 2) * MAX_OFFSET_M
    target_points = offsets[batch, target].float() * MAX_OFFSET_M
    target_points = target_points[source] - delta[neighbor, None] * target_points.new_tensor(CELL)
    orders = torch.stack(test_point_orders(target_points, True))
    errors = (prediction - orders).norm(dim=-1).mean(-1)
    best = orders[errors.argmin(0), torch.arange(len(prediction), device=raw.device)]
    vertex = F.smooth_l1_loss(prediction, best, beta=.35)
    center = F.smooth_l1_loss(prediction.mean(1), best.mean(1), beta=.35)
    edge = F.smooth_l1_loss(prediction.roll(-1, 1) - prediction, best.roll(-1, 1) - best, beta=.35)
    lower, upper = prediction.amin(1), prediction.amax(1)
    a, b = best.amin(1), best.amax(1)
    overlap = (torch.minimum(upper, b) - torch.maximum(lower, a)).clamp_min(0).prod(1)
    union = (upper - lower).prod(1) + (b - a).prod(1) - overlap
    return vertex + .45 * center + .25 * edge + .2 * (1 - overlap / union.clamp_min(1.e-4)).mean()


def fit_geometry(head, optimizer, data, rng, args):
    fitting = data.fit[(data.cells[data.fit] >= 0).any(1)]
    sizes = Counter(item['id'] for index in fitting for item in data.labels[index])
    probability = np.array([max(1 / sizes[item['id']] for item in data.labels[index]) for index in fitting])
    extra = rng.choice(fitting, len(fitting) // 3, replace=True, p=probability / probability.sum())
    order = rng.permutation(np.r_[fitting, extra])
    total = 0.
    for indices in blocks(order, args.batch_size):
        ground, shared = feature_batch(*data.assets, indices, args.device)
        anchors = torch.from_numpy(data.cells[indices]).to(args.device)
        offsets = torch.from_numpy(data.offsets[indices]).to(args.device)
        if rng.random() < .5:
            ground = F.pixel_unshuffle(F.pixel_shuffle(ground, 2).flip(-1), 2)
            shared = shared.flip(-1)
            y = anchors.remainder(SIZE[1])
            anchors = torch.where(anchors >= 0, anchors - 2 * y + SIZE[1] - 1, anchors)
            offsets = offsets * offsets.new_tensor((1., -1.))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            raw = head(ground, shared)[KIND]
        loss = geometry_loss(raw, anchors, offsets)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite crosswalk regression loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.vectors.geometry_refiners[KIND].parameters(), 5.)
        optimizer.step()
        total += float(loss.detach()) * len(indices)
    return total / len(order)


@torch.inference_mode()
def geometry_metrics(head, data, selected, args):
    summary = Counter()
    nearest = []
    eligible = np.array([position for position in selected if data.labels[position]])
    for indices in blocks(eligible, args.batch_size):
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            values = head(*feature_batch(*data.assets, indices, args.device))[KIND].float().cpu().numpy()
        for value, index in zip(values, indices, strict=True):
            counts, errors = geometry_counts(value, data.labels[index])
            summary.update(counts)
            nearest.extend(errors)
    return {**summary, 'median_nearby_error_m': float(np.median(nearest)) if nearest else None}


def weights(head):
    return {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}


def checkpoint(path, source, state, epoch, phase):
    result = {**source, 'state_dict': state, 'geometry_refinement_kinds': (KIND,), 'crosswalk_geometry_epoch': epoch,
              'crosswalk_geometry_phase': phase}
    temp = path.with_suffix('.partial')
    torch.save(result, temp)
    torch.load(temp, map_location='cpu', weights_only=True)
    temp.replace(path)


def train(args):
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.manual_seed(15219)
    source = torch.load(args.source, map_location='cpu', weights_only=True)
    head = GroundedTrafficHead(source['kinds'], refinement_kinds=source['refinement_kinds'],
                              geometry_refinement_kinds=(KIND,)).eval()
    state = head.load_state_dict(source['state_dict'], strict=False)
    if state.unexpected_keys or any(not key.startswith('vectors.geometry_refiners.crosswalk.') for key in state.missing_keys):
        raise ValueError('Incompatible score baseline')
    args.output.mkdir(exist_ok=False)
    data = load_data(args, source, head)
    atomic_json(args.output / 'data.json', data.metadata)
    print(json.dumps(data.metadata), flush=True)
    if args.preflight:
        return
    head.requires_grad_(False).to(args.device)
    rng = np.random.default_rng(15219)
    positives = np.array([i for i in data.fit if data.labels[i]])
    check = np.sort(rng.choice(positives, min(len(positives), 96), replace=False))
    baseline = {'geometry': geometry_metrics(head, data, data.validation, args), 'operating': evaluate(head, data, args)[.95],
                'fit_geometry': geometry_metrics(head, data, check, args)}
    report = {'baseline': baseline, 'geometry_history': [], 'score_history': []}
    print(json.dumps({'baseline': baseline}), flush=True)
    geometry_module = head.vectors.geometry_refiners[KIND].requires_grad_(True)
    optimizer = torch.optim.AdamW(geometry_module.parameters(), lr=.0014, weight_decay=.0002)
    best = None
    for epoch in range(1, args.geometry_epochs + 1):
        loss = fit_geometry(head, optimizer, data, rng, args)
        valid = geometry_metrics(head, data, data.validation, args)
        rank = (valid.get('nearby_grid_matches', 0), -valid['median_nearby_error_m'])
        if best is None or rank > best['rank']:
            best = {'rank': rank, 'epoch': epoch, 'weights': weights(head), 'geometry': valid}
        entry = {'epoch': epoch, 'loss': loss, **valid}
        report['geometry_history'].append(entry)
        atomic_json(args.output / 'progress.json', report)
        print(json.dumps({'geometry': entry}), flush=True)
    for key, value in source['state_dict'].items():
        if not torch.equal(value, best['weights'][key]):
            raise ValueError(f'Geometry-only fit changed baseline weight {key}')
    head.load_state_dict(best['weights'])
    geometry_module.requires_grad_(False)
    report['geometry_only'] = {'epoch': best['epoch'], 'geometry': best['geometry'],
                               'operating': evaluate(head, data, args)[.95], 'fit_geometry': geometry_metrics(head, data, check, args)}
    checkpoint(args.output / 'geometry-only.pt', source, best['weights'], best['epoch'], 'geometry_only')
    score_module = head.vectors.refiners[KIND].requires_grad_(True)
    optimizer = torch.optim.AdamW(score_module.parameters(), lr=.0006, weight_decay=.0002)
    def rank_score(row):
        return (row['matched'] - 1.2 * row['direct_negative_detections'] - .25 * row['verified_negative_detections'],
                row['f1'], -row['all_detections'])
    selected = {'epoch': 0, 'operating': report['geometry_only']['operating'], 'weights': best['weights']}
    for epoch in range(1, args.score_epochs + 1):
        loss = fit_epoch(head, optimizer, data, rng, args)
        row = evaluate(head, data, args)[.95]
        if rank_score(row) > rank_score(selected['operating']):
            selected = {'epoch': epoch, 'operating': row, 'weights': weights(head)}
        report['score_history'].append({'epoch': epoch, 'loss': loss, 'operating': row})
        atomic_json(args.output / 'progress.json', report)
        print(json.dumps({'score': report['score_history'][-1]}), flush=True)
    head.load_state_dict(selected['weights'])
    report['selected'] = {'geometry_epoch': best['epoch'], 'score_epoch': selected['epoch'], 'threshold': .95,
                          'operating': selected['operating'], 'geometry': geometry_metrics(head, data, data.validation, args)}
    checkpoint(args.output / 'crosswalk-geometry-head.pt', source, selected['weights'], best['epoch'],
               'geometry_and_score' if selected['epoch'] else 'geometry_only')
    atomic_json(args.output / 'validation.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('map', 'collection', 'positives', 'negative-review', 'features', 'source', 'output'):
        parser.add_argument('--' + argument, type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--geometry-epochs', type=int, default=20)
    parser.add_argument('--score-epochs', type=int, default=10)
    parser.add_argument('--preflight', action='store_true')
    train(parser.parse_args())
