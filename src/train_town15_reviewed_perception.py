"""Fit the sensor-anchored paint head on the reviewed Town15 route collection."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
import torch
from torch.nn import functional as F

from bev_policy import CAMERAS, X_RANGE, Y_RANGE
from bev_vector_targets import polygon_points
from export_road_context import RoadContext
from grounded_traffic import GroundedTrafficHead
from project_road_camera import camera_projection, transform
from refine_town15_perception import score
from town15_element_targets import GEOMETRIES
from town15_fit_cache import atomic_json
from traffic_vectors import CELL, ORIGIN, SIZE, targets_for, traffic_loss, vector_record
from train_town15_full_fit import CUTS


KINDS = ('stop_line', 'crosswalk', 'direction_arrow', 'stop_slow_marking')
LOCAL_RADIUS_M = 3.
MONITOR_ROUTES = ('07', '11', '20', '24')


def eligible_vectors(row, rig, instances, shapes):
    pose = row['label_pose']
    xyz, yaw = np.asarray(pose['xyz_m']), pose['yaw_rad']
    cosine, sine = math.cos(yaw), math.sin(yaw)
    inverse_yaw = np.array([[cosine, -sine], [sine, cosine]])
    vicinity = {}
    for identifier, (kind, world) in instances.items():
        local = (world[:, :2] - xyz[:2]) @ inverse_yaw
        cx, cy = local.mean(axis=0)
        if (not all((X_RANGE[0] < pt[0] < X_RANGE[1] and Y_RANGE[0] < pt[1] < Y_RANGE[1]) for pt in local)
                or not 3.5 <= math.hypot(cx, cy) <= 24. or abs(world[:,2].mean() - xyz[2]) > 4.):
            continue
        vicinity[identifier] = kind, world, local
    if not vicinity:
        return []
    ego = transform(xyz, yaw_deg=math.degrees(yaw), pitch_deg=pose['pitch_deg'], roll_deg=pose['roll_deg'])
    features = [(world, {'id': key, 'geometry': GEOMETRIES[kind]}) for key, (kind, world, _) in vicinity.items()]
    visible = set()
    for name in CAMERAS:
        projection = camera_projection(ego, {}, rig[name], features)
        size = np.asarray(projection['image_size_px'])
        for item in projection['features']:
            pixels = np.asarray(item['points_px'])
            span = np.ptp(pixels, axis=0)
            if (np.all(pixels.min(axis=0) >= 4) and np.all(pixels.max(axis=0) < size - 4)
                    and span.max() >= 15. and (item['geometry'] == 'LineString' or span.prod() >= 38.)):
                visible.add(item['id'])
    vectors = []
    for identifier, (kind, _, local) in vicinity.items():
        if identifier not in visible:
            continue
        if GEOMETRIES[kind] == 'Polygon':
            shape = Polygon(local).buffer(0)
            if not isinstance(shape, Polygon) or shape.area < .4:
                continue
            local = polygon_points(shape, shapes[kind])
        vectors.append(vector_record(kind, local.round(3).tolist(), shape_type=GEOMETRIES[kind]))
    return vectors


def prepare(args, head, cache):
    review = json.loads((args.collection / 'verified-elements.json').read_text())
    context = RoadContext(args.map.read_text())
    if context.map_sha256 != cache['map_sha256'] or review['map_sha256'] != cache['map_sha256'] or review['split'] != 'train':
        raise ValueError('Expect reviewed training labels from the same Town15 map')
    geometry = {item['id']: item['world'] for item in context.objects}
    targets, uncertain = defaultdict(dict), defaultdict(list)
    for record in review['physical_observations']:
        if record['kind'] in KINDS[1:]:
            targets[record['route']][record['id']] = record['kind'], geometry[record['id']]
    for record in review['painted_stop_lines']:
        if record['source'] != 'multi-view camera paint endpoints' or len(record['camera_observations']) < 2:
            raise ValueError('A paint target requires physical multi-camera evidence')
        targets[record['route']][record['id']] = 'stop_line', np.asarray(record['world'])
    for record in review['unresolved']:
        if record['candidate_kind'] in KINDS[1:]:
            uncertain[record['route']].append((record['candidate_kind'], geometry[record['id']][:,:2].mean(axis=0)))
    centers = head.vectors.centers.cpu().numpy()
    shapes = head.vectors.shapes
    all_labels, known, cells, points, route_ids = [], [], [], [], []
    counts = Counter()
    for item in cache['routes']:
        route = item['route']
        folder = args.collection / 'captures/train' / route
        rig = json.loads((folder / 'manifest.json').read_text())['calibration']
        rows = list(map(json.loads, (folder / 'samples.jsonl').read_text().splitlines()))
        if len(rows) != item['frames'] or item['start'] != len(all_labels):
            raise ValueError(f'Labels and feature cache disagree for {route}')
        for row in rows:
            labels = eligible_vectors(row, rig, targets[route], shapes)
            features = [(vector['kind'], np.asarray(vector['points'][:-1] if vector['geometry'] == 'Polygon'
                                                  else vector['points'])) for vector in labels]
            _, anchors, offsets = targets_for(features, centers, shapes=shapes)
            neighborhood = np.zeros((len(KINDS), *SIZE), dtype=bool)
            for kind, coordinates in features:
                neighborhood[KINDS.index(kind)] |= np.square(centers - coordinates.mean(0)).sum(-1) <= LOCAL_RADIUS_M**2
            pose = row['label_pose']
            c, s = math.cos(pose['yaw_rad']), math.sin(pose['yaw_rad'])
            for kind, center in uncertain[route]:
                local = (center - pose['xyz_m'][:2]) @ np.array([[c, -s], [s, c]])
                neighborhood[KINDS.index(kind)] &= np.square(centers - local).sum(-1) > LOCAL_RADIUS_M**2
            counts.update(kind for kind, _ in features)
            all_labels.append(labels)
            known.append(neighborhood)
            cells.append(anchors)
            points.append(offsets)
            route_ids.append(route)
    return all_labels, np.stack(known), np.stack(cells), np.stack(points), np.asarray(route_ids), dict(counts)


def initialize(path):
    initial = torch.load(path, map_location='cpu', weights_only=True)
    head = GroundedTrafficHead(KINDS)
    weights = head.state_dict()
    # The previous stop-line classifier saw map controls. Fit its outputs from physical paint only.
    weights.update({key: value for key, value in initial['state_dict'].items()
                    if key in weights and not key.startswith('vectors.outputs.stop_line.')})
    head.load_state_dict(weights)
    return head


def nearby_predictions(vectors, known):
    accepted = []
    for vector in vectors:
        center = np.asarray(vector['points'][:-1] if vector['geometry'] == 'Polygon' else vector['points']).mean(axis=0)
        x, y = np.clip(np.floor((center - ORIGIN) / CELL).astype(int), 0, np.array(SIZE) - 1)
        if known[KINDS.index(vector['kind']), x, y]:
            accepted.append(vector)
    return accepted


def feature_batch(ground, shared, ids, device):
    return tuple(torch.from_numpy(array[ids]).to(device).float() for array in (ground, shared))


@torch.inference_mode()
def evaluate(head, ground, shared, monitor, labels, known, args):
    head.eval()
    decoded = []
    for ids in blocks(monitor, args.batch_size):
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            output = head(*feature_batch(ground, shared, ids, args.device))
        predictions = head.vectors.decode({kind: value.float() for kind, value in output.items()},
                                           dict.fromkeys(KINDS, min(CUTS)))
        decoded.extend(nearby_predictions(vectors, known[index]) for index, vectors in zip(ids, predictions, strict=True))
    return score(decoded, [labels[index] for index in monitor], KINDS)


def blocks(ids, batch_size):
    return (ids[start:start + batch_size] for start in range(0, len(ids), batch_size))


def fit_epoch(head, optimizer, ground, shared, fitting, known, cells, offsets, rng, args):
    rare = [fitting[(cells[fitting, KINDS.index(kind)] >= 0).any(axis=1)] for kind in ('stop_line', 'stop_slow_marking')]
    extras = [rng.choice(ids, size=min(len(fitting) // 6, 3 * len(ids)), replace=True) for ids in rare if len(ids)]
    order = rng.permutation(np.concatenate([fitting, *extras]))
    total = 0.
    for ids in blocks(order, args.batch_size):
        projected, context = feature_batch(ground, shared, ids, args.device)
        mask, anchors, target = (torch.from_numpy(array[ids]).to(args.device) for array in (known, cells, offsets))
        visible = projected[:, 20:].amax(1) > .5
        mask &= visible[:, None]
        if rng.random() < .5:
            projected = F.pixel_unshuffle(F.pixel_shuffle(projected, 2).flip(-1), 2)
            context = context.flip(-1)
            y = anchors.remainder(SIZE[1])
            anchors = torch.where(anchors >= 0, anchors - 2 * y + SIZE[1] - 1, anchors)
            target = target * target.new_tensor((1., -1.))
            mask = mask.flip(-1)
            visible = visible.flip(-1)
        heatmap = torch.zeros((len(ids), len(KINDS), SIZE[0] * SIZE[1]), device=args.device)
        heatmap.scatter_add_(-1, anchors.long().clamp_min(0), (anchors >= 0).float())
        heatmap = heatmap.unflatten(-1, SIZE)
        optimizer.zero_grad(set_to_none=True)
        # Unreviewed cells can enforce appearance consistency without becoming category labels.
        head.eval()
        consistency_kinds = ('crosswalk', 'direction_arrow', 'stop_slow_marking')
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            with torch.no_grad():
                reference = head(projected, context)
            head.train()
            output = head(projected, context)
        loss = traffic_loss({kind: value.float() for kind, value in output.items()}, heatmap,
                            anchors, target, KINDS, known=mask, shapes=head.vectors.shapes, geometries=GEOMETRIES,
                            balance_confidence=True, strict_centers=True, geometry_weight=12., rank_centers=True,
                            geometry_ranked_anchors=KINDS, fine_geometry=KINDS, polygon_edges=('crosswalk',))
        for kind in consistency_kinds:
            index = KINDS.index(kind)
            unknown = visible & ~mask[:, index] & (heatmap[:, index] == 0)
            delta = output[kind][:, 0].float().sigmoid() - reference[kind][:, 0].float().sigmoid()
            loss = loss + .08 * (delta.square() * unknown).sum() / unknown.sum().clamp_min(1)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite reviewed perception loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5.)
        optimizer.step()
        total += float(loss.detach()) * len(ids)
    return total / len(order)


def optimizer_for(head):
    return torch.optim.AdamW(head.parameters(), lr=.00065, weight_decay=.0002)


def train(args):
    torch.manual_seed(15126)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    rng = np.random.default_rng(15126)
    cache = json.loads((args.features / 'manifest.json').read_text())
    ground, shared = (np.load(args.features / name, mmap_mode='r') for name in ('ground.npy', 'shared.npy'))
    head = initialize(args.initial)
    labels, known, cells, offsets, routes, counts = prepare(args, head, cache)
    if len(routes) != len(ground) or len(routes) != len(shared):
        raise ValueError('Mismatched label and feature dimensions')
    annotated = np.where((cells >= 0).any(axis=(1, 2)))[0]
    reserve = np.isin([route[-2:] for route in routes], MONITOR_ROUTES)
    monitor = annotated[reserve[annotated]][::2]
    fitting = np.where(~reserve)[0]
    monitor_counts = Counter(item['kind'] for index in monitor for item in labels[index])
    if set(monitor_counts) != set(KINDS):
        raise ValueError(f'The training-route monitor needs a positive example of each class: {monitor_counts}')
    report = {'map_sha256': cache['map_sha256'], 'routes': cache['routes'], 'recorded_frames': len(routes),
              'supervised_frames': len(annotated), 'supervised_routes': sorted(set(routes[annotated])),
              'label_instances_by_frame': counts, 'monitor_frames': len(monitor), 'monitor_targets': monitor_counts,
              'monitor_routes': sorted(set(routes[monitor])), 'supervised_classes': KINDS,
              'unreviewed_frame_loss': 'appearance consistency for non-stop paint classes without target labels',
              'stop_line_source': 'triangulated original camera endpoints, checked against recorded LiDAR',
              'stop_line_output_initialization': 'fresh weights',
              'frozen_backbone': cache['checkpoint'], 'history': []}
    atomic_json(args.output / 'training.json', report)
    print(json.dumps({key: report[key] for key in ('recorded_frames', 'supervised_frames', 'label_instances_by_frame',
                                                   'monitor_targets')}), flush=True)
    head.to(args.device)
    optimizer = optimizer_for(head)
    best = (-1., 0, {})
    for epoch in range(1, args.epochs + 1):
        loss = fit_epoch(head, optimizer, ground, shared, fitting, known, cells, offsets, rng, args)
        metrics, cuts = evaluate(head, ground, shared, monitor, labels, known, args)
        report['history'].append({'epoch': epoch, 'loss': loss, 'monitor': metrics, 'thresholds': cuts})
        if metrics['macro_f1'] > best[0]:
            best = metrics['macro_f1'], epoch, cuts
        print(json.dumps({'epoch': epoch, 'loss': loss, 'monitor_f1': metrics['macro_f1']}), flush=True)
        atomic_json(args.output / 'training.json', report)
    _, selected_epoch, cuts = best
    torch.manual_seed(15126)
    rng = np.random.default_rng(15126)
    head = initialize(args.initial).to(args.device)
    optimizer = optimizer_for(head)
    report['refit_loss'] = []
    for epoch in range(1, selected_epoch + 1):
        loss = fit_epoch(head, optimizer, ground, shared, np.arange(len(routes)), known, cells, offsets, rng, args)
        report['refit_loss'].append(loss)
        print(json.dumps({'refit_epoch': epoch, 'loss': loss}), flush=True)
    final = {'kinds': KINDS, 'state_dict': {key: value.cpu() for key, value in head.state_dict().items()},
             'thresholds': cuts, 'epoch': selected_epoch, 'trained_routes': sorted(set(routes.tolist())),
             'map_sha256': cache['map_sha256']}
    temporary = args.output / 'paint-head.pt.partial'
    torch.save(final, temporary)
    temporary.replace(args.output / 'paint-head.pt')
    atomic_json(args.output / 'training.json', {**report, 'selected_epoch': selected_epoch, 'thresholds': cuts})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('map', 'collection', 'features', 'initial', 'output'):
        parser.add_argument('--' + argument, type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=40)
    parser.add_argument('--epochs', type=int, default=12)
    train(parser.parse_args())
