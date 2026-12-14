"""Fit a sensor-only topology head using CARLA road geometry as offline supervision."""

import argparse
from bisect import bisect_right
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from bev_policy import BEV_SIZE, X_RANGE, Y_RANGE, TemporalBEV, camera_size, matches_sensor_rig, plane, relative_pose
from camera_calibration_hint import reflect_camera_parameters
from bev_topology import EDGE_OFFSETS, mirror_labels
from campus_route import connect, locate
from train_bev import Demonstrations


class RoadTargets:
    def __init__(self, carla_map):
        self.map = carla_map
        segments, widths = [], []
        for start in carla_map.generate_waypoints(1.15):
            a = start.transform.location
            for successor in start.next(1.15):
                b = successor.transform.location
                if 0.15 < a.distance(b) < 2.5:
                    segments.append(((a.x, a.y, a.z), (b.x, b.y, b.z)))
                    widths.append(start.lane_width / 2)
        self.segments = np.asarray(segments, dtype=np.float32)
        self.widths = np.asarray(widths, dtype=np.float32)
        self.midpoints = self.segments.mean(axis=1)
        self.centers = torch.stack(plane(), -1).numpy().reshape(-1, 2)
        self.base = np.array([X_RANGE[0], Y_RANGE[0]], dtype=np.float32)
        self.cell = (np.array([X_RANGE[1], Y_RANGE[1]], dtype=np.float32) - self.base) / BEV_SIZE

    def poses(self, rows):
        def location(row):
            point = locate(self.map, row['gnss'])
            return point.x, point.y, point.z

        if any('compass_rad' not in row['imu'] for row in rows):
            raise ValueError('Topology supervision requires recorded compass headings')
        pos = np.asarray([location(row) for row in rows])
        imu = np.unwrap([row['imu']['compass_rad'] - np.pi / 2 for row in rows])
        odom = np.array([[row['odom'][name] for name in ('x_m', 'y_m', 'yaw_rad')] for row in rows])
        corrected = pos.copy()
        for index in range(len(pos)):
            region = slice(max(0, index - 6), index + 7)
            heading = np.median(imu[region] - odom[region, 2])
            c, s = np.cos(heading), np.sin(heading)
            delta = odom[region, :2] - odom[index, :2]
            xy = delta @ [[c, s], [-s, c]]
            corrected[index, :2] = np.median(pos[region, :2] - xy, axis=0)
        return np.column_stack((corrected, imu))

    def raster(self, pose):
        x, y, z, heading = pose
        delta = self.midpoints - [x, y, z]
        nearby = (np.square(delta[:, :2]).sum(1) < 36 ** 2) & (abs(delta[:, 2]) < 2.6)
        c, s = np.cos(heading), np.sin(heading)
        points = ((self.segments[nearby, :, :2] - [x, y]) @ [[c, -s], [s, c]]).astype(np.float32)
        widths = self.widths[nearby]
        target = np.zeros((2 + len(EDGE_OFFSETS), BEV_SIZE, BEV_SIZE), dtype=np.uint8)
        if not len(points):
            return target
        start, delta = points[:, 0], points[:, 1] - points[:, 0]
        difference = self.centers[None] - start[:, None]
        projection = np.clip((difference * delta[:, None]).sum(-1) / np.square(delta).sum(-1).clip(.001)[:, None], 0, 1)
        distance = np.square(difference - projection[..., None] * delta[:, None]).sum(-1)
        target[0] = (distance <= np.square(widths[:, None])).any(0).reshape(BEV_SIZE, BEV_SIZE)
        # Dense samples establish the actual adjacent cells traversed by each lane segment.
        fine = start[:, None] + delta[:, None] * np.linspace(0, 1, 9, dtype=np.float32)[None, :, None]
        cells = np.floor((fine - self.base) / self.cell).astype(int)
        before, after = cells[:, :-1].reshape(-1, 2), cells[:, 1:].reshape(-1, 2)
        reverse = (before[:, 0] > after[:, 0]) | ((before[:, 0] == after[:, 0]) & (before[:, 1] > after[:, 1]))
        before[reverse], after[reverse] = after[reverse].copy(), before[reverse].copy()
        valid = ((before >= 0) & (before < BEV_SIZE) & (after >= 0) & (after < BEV_SIZE)).all(1)
        for index, direction in enumerate(EDGE_OFFSETS, 2):
            from_cells = before[valid & ((after - before) == direction).all(1)]
            target[index, from_cells[:, 0], from_cells[:, 1]] = 1
        cells = cells.reshape(-1, 2)
        cells = cells[((cells >= 0) & (cells < BEV_SIZE)).all(1)]
        target[1, cells[:, 0], cells[:, 1]] = 1
        return target


def cache_features(model, dataset, targets, stride, reflect):
    batches = []
    camera_calibration = model.camera_parameters(dataset.calibration)
    mirror_calibration = reflect_camera_parameters(camera_calibration) if camera_calibration is not None else None
    with torch.no_grad():
        for episode in dataset.episodes:
            poses = targets.poses(episode['rows'])
            times = episode['time']
            indices = np.arange(0, len(times), stride)
            for block in np.array_split(indices, max(1, (len(indices) + 47) // 48)):
                previous = [max(0, bisect_right(times, times[i] - .32, hi=i) - 1) for i in block]
                pair = np.column_stack((previous, block))
                rgb = torch.from_numpy(episode['rgb'][pair])
                lidar = torch.from_numpy(episode['lidar'][pair])
                motion = torch.from_numpy(np.stack([relative_pose(episode['rows'][a], episode['rows'][b]) for a, b in pair]))
                label = np.stack([targets.raster(poses[i]) for i in block])
                bev = model.encode_bev(rgb, lidar, motion, camera_calibration=camera_calibration)
                batches.append((bev.half(), torch.from_numpy(label)))
                if reflect:
                    motion[:, 1:] *= -1
                    features = model.encode_bev(rgb[:, :, [0, 2, 1, 3]].flip(-1), lidar.flip(-1), motion,
                                                camera_calibration=mirror_calibration)
                    batches.append((features.half(), torch.from_numpy(np.stack([mirror_labels(target) for target in label]))))
    return TensorDataset(torch.cat([a for a, _ in batches]), torch.cat([b for _, b in batches]))


def loss_fn(logits, target, weight):
    error = F.binary_cross_entropy_with_logits(logits, target.float(), pos_weight=weight, reduction='none')
    return (error.mean((0, 2, 3)) * logits.new_tensor([1.5, 1.2, 1, 1, 1, 1])).mean()


def metrics(head, loader, weight):
    thresholds = torch.arange(.25, .86, .05)
    tp, fp, fn = (torch.zeros(len(thresholds), 6, dtype=torch.int64) for _ in range(3))
    total = 0.0
    head.eval()
    with torch.no_grad():
        for features, target in loader:
            logits = head(features.float())
            total += float(loss_fn(logits, target, weight)) * len(target)
            probability = logits.sigmoid()
            positive = target.bool()
            for index, threshold in enumerate(thresholds):
                predicted = probability >= threshold
                tp[index] += (predicted & positive).sum((0, 2, 3))
                fp[index] += (predicted & ~positive).sum((0, 2, 3))
                fn[index] += (~predicted & positive).sum((0, 2, 3))
    summary = {}
    chosen = []
    for name, channels in (('road', slice(0, 1)), ('node', slice(1, 2)), ('edge', slice(2, 6))):
        hit, wrong, missed = [value[:, channels].sum(1) for value in (tp, fp, fn)]
        f1 = 2 * hit / (2 * hit + wrong + missed).clamp_min(1)
        best = int(f1.argmax())
        chosen.append(round(float(thresholds[best]), 2))
        summary[name] = {'f1': float(f1[best]), 'iou': float(hit[best] / (hit[best] + wrong[best] + missed[best]).clamp_min(1))}
    summary['loss'] = total / len(loader.dataset)
    return summary, chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', nargs='+', type=Path, required=True)
    parser.add_argument('--validation', nargs='+', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--stride', type=int, default=2)
    args = parser.parse_args()
    if min(args.epochs, args.threads, args.stride) < 1 or args.output.exists():
        parser.error('Choose positive training settings and a new output directory')
    torch.manual_seed(2026)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    base = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = TemporalBEV(base['calibration'], structured=base['structured'], topology=True,
                        image_encoder=base.get('image_encoder'), camera_lift=base.get('camera_lift'),
                        temporal_fusion=base.get('temporal_fusion'), calibration_hint=base.get('calibration_hint',False),
                        high_res_detail=base.get('high_res_detail',False))
    missing, unexpected = model.load_state_dict(base['state_dict'], strict=False)
    if unexpected or any(not key.startswith('topology_head.') for key in missing):
        raise ValueError('The driving checkpoint does not match TemporalBEV')
    model.requires_grad_(False).eval()
    head = model.topology_head.requires_grad_(True)
    _, world = connect()
    targets = RoadTargets(world.get_map())
    train, validation = (Demonstrations(paths, True, camera_size(base)) for paths in (args.train, args.validation))
    train_routes, val_routes = ([row['route'] for row in dataset.routes] for dataset in (train, validation))
    if set(train_routes) & set(val_routes) or min(len(train), len(validation)) == 0:
        raise ValueError('Use separate, nonempty training and validation routes')
    if not all(matches_sensor_rig(dataset.calibration, base) for dataset in (train, validation)):
        raise ValueError('Topology training and checkpoint sensor rigs differ')
    train_set = cache_features(model, train, targets, args.stride, True)
    val_set = cache_features(model, validation, targets, args.stride, False)
    train_loader, val_loader = DataLoader(train_set, batch_size=32, shuffle=True), DataLoader(val_set, batch_size=48)
    positive = train_set.tensors[1].float().mean((0, 2, 3)).clamp_min(.001)
    weight = ((1 - positive) / positive).sqrt().clamp_min(1)[:, None, None]
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0015, weight_decay=.0003)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'train_routes': train_routes, 'validation_routes': val_routes, 'train_examples': len(train_set),
              'validation_examples': len(val_set), 'task': 'road surface, centerline nodes and four undirected edge directions',
              'supervision': 'CARLA lane geometry aligned to GNSS/odom offline', 'epochs': []}
    print(f'Cached {len(train_set)} training and {len(val_set)} validation observations', flush=True)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        head.train()
        for features, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss_fn(head(features.float()), labels, weight).backward()
            optimizer.step()
        result, thresholds = metrics(head, val_loader, weight)
        score = .2 * result['road']['f1'] + .3 * result['node']['f1'] + .5 * result['edge']['f1']
        entry = {'epoch': epoch, 'validation': result, 'thresholds': thresholds, 'wall_s': time.monotonic() - start}
        report['epochs'].append(entry)
        print(json.dumps(entry), flush=True)
        if score > best:
            best = score
            report['best_epoch'] = epoch
            temporary = args.output / 'policy.tmp'
            torch.save({**base, 'state_dict': model.state_dict(), 'topology': {'thresholds': thresholds, 'epoch': epoch,
                        'trained_routes': train_routes, 'validation_routes': val_routes}}, temporary)
            temporary.replace(args.output / 'policy.pt')
        (args.output / 'training.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
