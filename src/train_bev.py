"""Train the temporal BEV driving network using route-level splits."""

import argparse
from bisect import bisect_right
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from bev_policy import ACTIONS, CAMERAS, IMAGE_SIZE, SECONDS, TemporalBEV, lidar_grid, relative_pose, resize_camera, route_state


def rows(path):
    with path.open() as file:
        return [json.loads(line) for line in file]


def read_camera_images(directory, sample, image_size=IMAGE_SIZE):
    pictures = []
    for camera in CAMERAS:
        with Image.open(directory / sample['files'][camera]) as img:
            pictures.append(resize_camera(img, image_size))
    return np.stack(pictures)


def read_sensors(directory, sample, calibration, use_camera, image_size=IMAGE_SIZE):
    rgb = read_camera_images(directory, sample, image_size) if use_camera else None
    points = np.load(directory / sample['files']['lidar'], allow_pickle=False)
    if points.ndim != 2 or points.shape[1] != 4 or len(points) < 300 or not np.isfinite(points).all():
        raise ValueError('Invalid local LiDAR observation')
    return rgb, lidar_grid(points, calibration['lidar']['mount'])


class Demonstrations(Dataset):
    def __init__(self, directories, use_camera, image_size=IMAGE_SIZE, *, lazy=False):
        self.episodes = []
        self.indices = []
        self.use_camera = use_camera
        self.image_size = image_size
        self.lazy = lazy
        self.calibration = None
        self.routes = []
        self.excluded = []
        for directory in directories:
            self.add(directory)

    def add(self, directory):
        info = json.loads((directory / 'manifest.json').read_text())
        if info['status'] != 'complete' or not info['arrived'] or info['collision_events']:
            raise ValueError(f'Unqualified expert episode {directory}')
        if not 0.82 <= info['traveled_m'] / info['expert_plan_distance_m'] <= 1.16:
            route = info['route']['id']
            self.excluded.append({'route': route, 'reason': 'distance differs substantially from the expert plan'})
            print(f'Excluded {route}: excess or insufficient distance for the planned route', flush=True)
            return
        if info.get('sensor_mode', 'fusion') == 'lidar' and self.use_camera:
            raise ValueError(f'Camera data missing in {directory}')
        if len(info['route']['anchors']) != 4 or not info['map'].endswith('/Town15'):
            raise ValueError('Expected Town15 and exactly four sparse anchors')
        captures = info['capture']
        if len(captures['dropped_frames']) > 0.04 * captures['expected_frames']:
            raise ValueError(f'Too many incomplete sensor observations in {directory}')
        samples, labels = rows(directory / 'samples.jsonl'), rows(directory / 'labels.jsonl')
        if len(samples) != len(labels) or len(samples) != info['samples']:
            raise ValueError(f'Incomplete episode {directory}')
        if self.calibration is None:
            self.calibration = info['calibration']
        elif self.calibration != info['calibration']:
            raise ValueError('Vehicle sensor geometry differs between episodes')
        timestamps = [row['sim_time_s'] for row in samples]
        rgb, grids, states, routes = [], [], [], []
        for sample, label in zip(samples, labels):
            if sample['frame'] != label['frame'] or max(abs(t - sample['sim_time_s']) for t in sample['capture_times_s'].values()) > 0.003:
                raise ValueError(f'Misaligned input and action at {sample["frame"]}')
            if not self.lazy:
                images, grid = read_sensors(directory, sample, info['calibration'], self.use_camera, self.image_size)
                if self.use_camera:
                    rgb.append(images)
                grids.append(grid)
            states.append(route_state(sample, info['route'], info['vehicle']))
            routes.append(sample['navigation']['maneuver'])
        ep_index = len(self.episodes)
        episode = {'rgb':np.stack(rgb) if rgb else None,'lidar':np.stack(grids) if grids else None,
                   'directory':directory,'state':np.stack(states),
                   'rows': samples, 'labels': labels, 'time': timestamps}
        self.episodes.append(episode)
        self.indices.extend((ep_index, index) for index in range(len(samples)))
        self.routes.append({'route': info['route']['id'], 'frames': len(samples), 'traveled_m': info['traveled_m'],
                            'yield_observed': bool(info.get('scene', {}).get('yield_observed')),
                            'delivery_stop': info['arrived'] and info['final_speed_mps'] < 0.25,
                            'stop_cues': routes.count('stop'), 'dropped_frames': len(captures['dropped_frames'])})

    def __len__(self):
        return len(self.indices)

    @staticmethod
    def previous_frame(episode, current):
        return max(0, bisect_right(episode['time'], episode['time'][current] - 0.32, hi=current) - 1)

    @staticmethod
    def driving_targets(episode, current):
        label = episode['labels'][current]
        actions = np.asarray([label['expert_action'][key] for key in ACTIONS], dtype=np.float32)
        targets = np.zeros((len(SECONDS), 3), dtype=np.float32)
        valid = np.zeros(len(SECONDS), dtype=bool)
        for index, waypoint in enumerate(label['future_trajectory']):
            if waypoint['valid']:
                targets[index] = (*waypoint['xyz_m'][:2], waypoint['speed_mps'])
                valid[index] = True
        speed = episode['rows'][current]['vehicle']['speed_mps']
        weight = 1.0 + 1.2 * (actions[2] > 0.25) + 0.4 * (abs(actions[0]) > 0.12)
        return actions, targets, valid, np.float32(weight), np.float32(speed)

    def __getitem__(self, item):
        episode_idx, current = self.indices[item]
        episode = self.episodes[episode_idx]
        previous = self.previous_frame(episode, current)
        pair = [previous, current]
        if self.lazy:
            observations = [read_sensors(episode['directory'],episode['rows'][index],self.calibration,
                                         self.use_camera,self.image_size) for index in pair]
            rgb = np.stack([item[0] for item in observations]) if self.use_camera else np.zeros((2,1),dtype=np.uint8)
            lidar = np.stack([item[1] for item in observations])
        else:
            rgb = episode['rgb'][pair] if self.use_camera else np.zeros((2, 1), dtype=np.uint8)
            lidar = episode['lidar'][pair]
        return (rgb, lidar, relative_pose(episode['rows'][previous], episode['rows'][current]),
                episode['state'][current], *self.driving_targets(episode, current))


def loss_fn(predicted_action, predicted_path, action, path, valid, weight):
    action_error = (F.smooth_l1_loss(predicted_action, action, reduction='none', beta=0.12)
                    * predicted_action.new_tensor([2.6, 1.0, 2.0])).mean(1)
    scales = predicted_path.new_tensor([[max(1, t * 3), max(1, t * 1.15), 2.5] for t in SECONDS])
    path_error = F.smooth_l1_loss(predicted_path / scales, path / scales, reduction='none', beta=0.23).mean(2)
    path_loss = (path_error * valid).sum(1) / valid.sum(1).clamp_min(1)
    return ((1.1 * action_error + 1.6 * path_loss) * weight).mean()


def mirror_examples(rgb, lidar, motion, state, action, path):
    """Reflect the complete observation and control contract about the ego centerline."""
    mask = torch.rand(len(action)) < 0.5
    if rgb.ndim == 6:
        rgb[mask] = rgb[mask][:, :, [0, 2, 1, 3]].flip(-1)
    lidar[mask] = lidar[mask].flip(-1)
    motion[mask, 1:] *= -1
    reflected = state[mask].clone()
    reflected[:, [1, 2]] = -reflected[:, [2, 1]]
    reflected[:, [3, 7]] *= -1
    reflected[:, [10, 11]] = reflected[:, [11, 10]]
    state[mask] = reflected
    action[mask, 0] *= -1
    path[mask, :, 1] *= -1
    return mask


def evaluate(model, loader, *, camera_only=False, camera_calibration=None, use_odometry_prior=False):
    model.eval()
    device = next(model.parameters()).device
    sum_action = torch.zeros(3, device=device)
    horizon = torch.tensor(SECONDS, device=device)
    loss = error = baseline = 0.0
    points = n = braking = brake_hits = 0
    odometry = {'use_odometry_prior': True} if use_odometry_prior else {}
    with torch.no_grad():
        for batch in loader:
            rgb, lidar, motion, state, action, path, valid, weight, speed = (
                value.to(device, non_blocking=True) for value in batch)
            if camera_only:
                lidar = torch.zeros_like(lidar)
            ap, pp = model(rgb, lidar, motion, state, camera_calibration=camera_calibration, **odometry)
            n += len(action)
            loss += float(loss_fn(ap, pp, action, path, valid, weight)) * len(action)
            sum_action += (ap - action).abs().sum(0)
            points += int(valid.sum())
            error += float(((pp[..., :2] - path[..., :2]).norm(dim=-1) * valid).sum())
            straight = torch.stack((speed[:, None] * horizon, torch.zeros_like(path[..., 1])), dim=-1)
            baseline += float(((straight - path[..., :2]).norm(dim=-1) * valid).sum())
            braking += int((action[:, 2] >= 0.25).sum())
            brake_hits += int(((action[:, 2] >= 0.25) & (ap[:, 2] >= 0.20)).sum())
    return {'loss': loss / n, 'action_mae': dict(zip(ACTIONS, (sum_action / n).tolist())),
            'trajectory_mean_error_m': error / max(1, points),
            'straight_trajectory_mean_error_m': baseline / max(1, points),
            'braking_examples': braking, 'braking_recall_at_0_2': brake_hits / max(1, braking)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, nargs='+', required=True)
    parser.add_argument('--validation', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--lidar-only', action='store_true')
    parser.add_argument('--unstructured', action='store_true', help='Reproduce the original unrestricted trajectory head')
    args = parser.parse_args()
    torch.manual_seed(2026)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    train, validation = (Demonstrations(group, not args.lidar_only) for group in (args.train, args.validation))
    train_routes, val_routes = ({route['route'] for route in dataset.routes} for dataset in (train, validation))
    if len(train_routes) < 2 or train_routes & val_routes:
        raise ValueError('At least two training routes and a separate validation route are required')
    if not any(route['yield_observed'] for route in train.routes):
        raise ValueError('The training split has no verified yielding demonstration')
    if train.calibration != validation.calibration:
        raise ValueError('Training and validation sensor calibration differ')
    if not val_routes:
        raise ValueError('No qualified validation route')
    args.output.mkdir(parents=True, exist_ok=False)
    model = TemporalBEV(train.calibration, use_camera=not args.lidar_only, structured=not args.unstructured)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.0002)
    train_loader = DataLoader(train, batch_size=32, shuffle=True)
    val_loader = DataLoader(validation, batch_size=48)
    report = {'model': 'TemporalBEV', 'decoder': 'unrestricted' if args.unstructured else 'forward-integrated speed and learned lateral path',
              'device': 'cpu', 'uses_camera': not args.lidar_only,
              'train': train.routes, 'validation': validation.routes, 'train_examples': len(train),
              'validation_examples': len(validation), 'epochs': [],
              'excluded': train.excluded + validation.excluded,
              'parameters': sum(value.numel() for value in model.parameters()), 'augmentation': 'ego-centered reflection'}
    best = float('inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.monotonic(), 0.0
        for rgb, lidar, motion, state, action, path, valid, weight, _ in train_loader:
            mirror_examples(rgb, lidar, motion, state, action, path)
            optimizer.zero_grad(set_to_none=True)
            ap, pp = model(rgb, lidar, motion, state)
            loss = loss_fn(ap, pp, action, path, valid, weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4)
            optimizer.step()
            total += float(loss.detach()) * len(action)
        val = evaluate(model, val_loader)
        metrics = {'epoch': epoch, 'train_loss': total / len(train), 'validation': val, 'wall_s': time.monotonic() - start}
        report['epochs'].append(metrics)
        print(json.dumps(metrics), flush=True)
        if val['loss'] < best:
            best = val['loss']
            report['best_epoch'] = epoch
            torch.save({'state_dict': model.state_dict(), 'calibration': train.calibration, 'use_camera': not args.lidar_only,
                        'structured': not args.unstructured,
                        'trained_routes': sorted(train_routes), 'validation_routes': sorted(val_routes), 'epoch': epoch},
                       args.output / 'policy.pt')
        (args.output / 'training.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
