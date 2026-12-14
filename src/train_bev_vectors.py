"""Train and validate the sensor-only TemporalBEV semantic vector head."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from shapely.geometry import LineString, Polygon, box

from bev_policy import X_RANGE, Y_RANGE, TemporalBEV, camera_size, matches_sensor_rig, plane
from camera_calibration_hint import reflect_camera_parameters
from bev_vector_recordings import VectorRecordings, temporal_inputs
from bev_vector_targets import OpenDriveVectors, encode_labels, feature_records, line_points, parts, polygon_points
from export_road_context import RoadContext
from semantic_vectors import KINDS, POINT_COUNTS, STYLES, select_vectors, test_point_orders, unpack_predictions, vector_loss


BOUNDS = (X_RANGE, Y_RANGE)
MATCH_M = 1.5
SCORE_CUTS = (.20, .30, .40, .50, .55, .60, .65, .70, .80)
MIRRORED_STYLE = {'solidbroken': 'brokensolid', 'brokensolid': 'solidbroken'}


def shifted_features(bev, labels, rng):
    x, y = plane()
    window = box(X_RANGE[0], Y_RANGE[0], X_RANGE[1], Y_RANGE[1])
    sampling, targets = [], []
    for frame in labels:
        yaw = rng.uniform(-.26, .26)
        shift = rng.uniform([-2.3,-1.7],[2.3,1.7])
        c, s = np.cos(yaw), np.sin(yaw)
        original_x, original_y = shift[0]+c*x-s*y, shift[1]+s*x+c*y
        u = 2*(original_y-Y_RANGE[0])/(Y_RANGE[1]-Y_RANGE[0])-1
        v = 2*(original_x-X_RANGE[0])/(X_RANGE[1]-X_RANGE[0])-1
        sampling.append(torch.stack((u,v),dim=-1))
        transformed = []
        for kind, style, points in frame:
            xy = (points-shift) @ [[c,-s],[s,c]]
            count = POINT_COUNTS[KINDS.index(kind)]
            if kind == 'crosswalk':
                clipped = Polygon(xy).buffer(0).intersection(window)
                transformed.extend((kind,style,polygon_points(shape,count)) for shape in parts(clipped,'Polygon')
                                   if shape.area >= 1.5)
            else:
                clipped = LineString(xy).intersection(window)
                transformed.extend((kind,style,line_points(shape,count)) for shape in parts(clipped,'LineString')
                                   if shape.length >= (1.0 if kind == 'stop_line' else 1.6))
        targets.append(transformed)
    return F.grid_sample(bev.float(),torch.stack(sampling),align_corners=False).half(),targets


def prepare(model, dataset, targets, stride, augment, spatial=False):
    batches, references = [], []
    rng = np.random.default_rng(2026)
    camera_calibration = model.camera_parameters(dataset.calibration)
    mirror_calibration = reflect_camera_parameters(camera_calibration) if camera_calibration is not None else None
    with torch.no_grad():
        for episode, route in zip(dataset.episodes, dataset.routes):
            frames = np.arange(0, len(episode['rows']), stride)
            start = len(references)
            for first in range(0, len(frames), 24):
                indices = frames[first:first + 24]
                labels = [targets.features(episode['rows'], i) for i in indices]
                references.extend(feature_records(features) for features in labels)
                rgb, lidar, motion = temporal_inputs(episode, indices)
                bev = model.encode_bev(rgb,lidar,motion,camera_calibration=camera_calibration)
                features = model.vector_features(bev,rgb,lidar).half()
                encoded = tuple(torch.from_numpy(np.stack(values))
                                for values in zip(*(encode_labels(label, BOUNDS) for label in labels)))
                batches.append((features, *encoded))
                if augment:
                    motion[:, 1:] *= -1
                    mirror_rgb, mirror_lidar = rgb[:,:,[0,2,1,3]].flip(-1),lidar.flip(-1)
                    bev = model.encode_bev(mirror_rgb,mirror_lidar,motion,camera_calibration=mirror_calibration)
                    reflected = model.vector_features(bev,mirror_rgb,mirror_lidar).half()
                    mirrored = [[(kind, MIRRORED_STYLE.get(style, style), points * [1, -1])
                                 for kind, style, points in label] for label in labels]
                    encoded = tuple(torch.from_numpy(np.stack(values))
                                    for values in zip(*(encode_labels(label, BOUNDS) for label in mirrored)))
                    batches.append((reflected, *encoded))
                    if spatial:
                        shifted, shifted_labels = shifted_features(features, labels, rng)
                        encoded = tuple(torch.from_numpy(np.stack(values))
                                        for values in zip(*(encode_labels(label, BOUNDS) for label in shifted_labels)))
                        batches.append((shifted, *encoded))
            counts = Counter(feature['kind'] for frame in references[start:] for feature in frame)
            styles = Counter(feature['style'] for frame in references[start:] for feature in frame if 'style' in feature)
            print(json.dumps({'route': route['route'], 'sampled_frames': len(frames),
                              'labels': dict(counts), 'lane_styles': dict(styles)}), flush=True)
    return TensorDataset(*(torch.cat(tensors) for tensors in zip(*batches))), references


def point_cost(prediction, target):
    if not len(prediction) or not len(target):
        return np.empty((len(prediction), len(target)))
    closed = prediction[0]['geometry'] == 'Polygon'
    proposed = np.array([item['points'] for item in prediction], dtype=np.float32)
    expected = np.array([item['points'] for item in target], dtype=np.float32)
    if closed:
        proposed, expected = proposed[:, :-1], expected[:, :-1]
    costs = [np.linalg.norm(proposed[:, None] - order[None], axis=-1).mean(-1)
             for order in test_point_orders(expected, closed)]
    return np.minimum.reduce(costs)


def metrics(predictions, references, fixed_thresholds=None, *, kinds=KINDS, score_cuts=SCORE_CUTS,
            match_m=MATCH_M, screen=None, style_kinds=('lane_marking',)):
    results, thresholds = {}, {}
    for kind in kinds:
        cuts = (fixed_thresholds[kind],) if fixed_thresholds else score_cuts
        totals = np.zeros((len(cuts), 5))
        style_labels = Counter()
        style_hits = [Counter() for _ in cuts]
        for predicted, labeled in zip(predictions, references):
            estimates = sorted((item for item in predicted if item['kind'] == kind),
                               key=lambda item: -item['score'])
            labels = [item for item in labeled if item['kind'] == kind]
            if kind in style_kinds:
                style_labels.update(item['style'] for item in labels if 'style' in item)
            distance = point_cost(estimates, labels)
            matched = []
            for index, estimate in enumerate(estimates):
                if not len(labels):
                    continue
                nearest = int(distance[index].argmin())
                error = float(distance[index, nearest])
                if error <= match_m:
                    distance[:, nearest] = np.inf
                    style = labels[nearest].get('style')
                    matched.append((estimate['score'],error,int(style is not None and estimate.get('style') == style),style))
            for index, (row, threshold) in enumerate(zip(totals,cuts)):
                accepted = [item for item in matched if item[0] >= threshold]
                row += [sum(item['score'] >= threshold for item in estimates), len(labels), len(accepted),
                        sum(item[1] for item in accepted), sum(item[2] for item in accepted)]
                if kind in style_kinds:
                    style_hits[index].update(item[3] for item in accepted if item[2])
        default = .60 if kind in {'stop_line', 'crosswalk'} else .40

        def rank(index):
            detections, labels, hits = totals[index, :3]
            passes = screen is not None and labels > 0 and (
                hits >= screen[0] * detections and hits >= screen[1] * labels)
            f1 = 2 * hits / max(1, detections + labels)
            return passes, f1, -abs(cuts[index] - default)

        chosen = max(range(len(cuts)), key=rank)
        detections, labels, hits, errors, correct_style = totals[chosen]
        results[kind] = {'targets': int(labels), 'predicted': int(detections), 'matched': int(hits),
                         'precision': float(hits / max(1, detections)), 'recall': float(hits / max(1, labels)),
                         'f1': float(2 * hits / max(1, detections + labels)),
                         'mean_point_error_m': float(errors / hits) if hits else None}
        if kind in style_kinds:
            results[kind]['style_accuracy_on_matches'] = float(correct_style / hits) if hits else None
            results[kind]['styles'] = {style:{'targets':count,'matched_with_correct_style':style_hits[chosen][style]}
                                       for style,count in sorted(style_labels.items())}
        thresholds[kind] = cuts[chosen]
    return results, thresholds


@torch.no_grad()
def validate(head, loader, references):
    predictions, error = [], 0.
    min_scores = dict.fromkeys(KINDS, min(SCORE_CUTS))
    head.eval()
    for features, *target in loader:
        output = head(features.float())
        error += float(vector_loss(output, *target)) * len(features)
        predictions.extend(select_vectors(detections, min_scores)
                           for detections in unpack_predictions(output, head.anchors.numpy(), min(SCORE_CUTS)))
    scores, thresholds = metrics(predictions, references)
    return error / len(references), scores, thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--train', nargs='+', type=Path, required=True)
    parser.add_argument('--validation', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--stride', type=int, default=2)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--warm-start',action='store_true',help='Initialize the semantic head from the checkpoint')
    parser.add_argument('--spatial-augmentation',action='store_true')
    parser.add_argument('--ground-detail',action='store_true',help='Add high-resolution camera and LiDAR road features')
    args = parser.parse_args()
    if min(args.epochs, args.stride, args.threads) < 1 or args.output.exists():
        parser.error('Use positive training settings and a new output directory')
    torch.manual_seed(2026)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    base = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    if not base['use_camera']:
        raise ValueError('The semantic vector training pipeline expects the surround cameras and LiDAR')
    model = TemporalBEV(base['calibration'], True, structured=base.get('structured', False),
                        topology=base.get('topology') is not None, semantic_vectors=True,
                        semantic_ground_detail=args.ground_detail, image_encoder=base.get('image_encoder'),
                        camera_lift=base.get('camera_lift'), temporal_fusion=base.get('temporal_fusion'),
                        calibration_hint=base.get('calibration_hint',False),high_res_detail=base.get('high_res_detail',False))
    missing, unexpected = model.load_state_dict(base['state_dict'], strict=False)
    if unexpected or any(not key.startswith('vector_head.') for key in missing):
        raise ValueError('Mismatched TemporalBEV checkpoint')
    if args.warm_start:
        if args.ground_detail != base['semantic_vectors'].get('ground_detail',False):
            raise ValueError('Warm start requires the same semantic feature configuration')
        model.vector_head.load_state_dict(base['semantic_vectors']['state_dict'])
    model.requires_grad_(False).eval()
    head = model.vector_head.requires_grad_(True)
    context = RoadContext(args.map.read_text())
    targets = OpenDriveVectors(context, BOUNDS)
    train, validation = (VectorRecordings(paths,True,camera_size(base)) for paths in (args.train,args.validation))
    train_routes, valid_routes = ([route['route'] for route in split.routes] for split in (train, validation))
    if not train_routes or not valid_routes or set(train_routes) & set(valid_routes):
        raise ValueError('Use disjoint, nonempty routes for training and validation')
    if not all(matches_sensor_rig(dataset.calibration, base) for dataset in (train, validation)):
        raise ValueError('Training and checkpoint sensor rigs differ')
    args.output.mkdir(parents=True)
    start = time.monotonic()
    for route in (*train.routes,*validation.routes):
        if route['map_sha256'] and route['map_sha256'] != context.map_sha256:
            raise ValueError(f'Map mismatch for {route["route"]}')
    train_set, train_refs = prepare(model, train, targets, args.stride, True, args.spatial_augmentation)
    valid_set, valid_refs = prepare(model, validation, targets, args.stride, False)
    print(f'Prepared {len(train_set)} training and {len(valid_set)} validation frames in {time.monotonic()-start:.1f} s', flush=True)
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    valid_loader = DataLoader(valid_set, batch_size=32)
    style_counts = Counter(item['style'] for frame in train_refs for item in frame if 'style' in item)
    largest = max(style_counts.values(),default=1)
    style_weights = torch.tensor([min(4.,(largest/max(1,style_counts[style]))**.5) for style in STYLES])
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0009 if args.warm_start else .0015, weight_decay=.0003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00025)
    report = {'schema': 'temporalbev-semantic-vector-training/v1', 'train_routes': train_routes,
              'validation_routes': valid_routes, 'train_examples': len(train_set), 'validation_examples': len(valid_set),
              'encoder_training_routes': base['trained_routes'],
              'train_labels_by_kind': dict(Counter(item['kind'] for frame in train_refs for item in frame)),
              'train_labels_by_style':dict(style_counts),'spatial_augmentation':args.spatial_augmentation,
              'ground_detail':args.ground_detail,
              'warm_start':str(args.checkpoint) if args.warm_start else None,
              'match_distance_m': MATCH_M, 'epochs': []}
    best = -1.
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        head.train()
        total = 0.
        for features, *label in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = vector_loss(head(features.float()), *label,style_weights=style_weights)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(features)
        scheduler.step()
        entry = {'epoch': epoch, 'train_loss': total / len(train_set)}
        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            validation_loss, scores, thresholds = validate(head, valid_loader, valid_refs)
            supported = [record['f1'] for record in scores.values() if record['targets']]
            rating = sum(supported) / max(1, len(supported))
            entry.update(validation_loss=validation_loss, validation=scores, thresholds=thresholds, macro_f1=rating)
            if rating > best:
                best = rating
                report['best_epoch'] = epoch
                temporary = args.output / 'policy.tmp'
                vector = {'state_dict': head.state_dict(), 'thresholds': thresholds, 'epoch': epoch,
                          'trained_routes': train_routes, 'validation_routes': valid_routes,
                          'ground_detail':args.ground_detail,
                          'initial_head_routes':base['semantic_vectors']['trained_routes'] if args.warm_start else [],
                          'map_sha256': context.map_sha256}
                torch.save({**base, 'semantic_vectors': vector}, temporary)
                temporary.replace(args.output / 'policy.pt')
        entry['seconds'] = round(time.monotonic() - start, 2)
        print(json.dumps(entry), flush=True)
        report['epochs'].append(entry)
        temporary = args.output / 'training.tmp'
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(args.output / 'training.json')


if __name__ == '__main__':
    main()
