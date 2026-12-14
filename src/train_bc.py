"""Fit a small offline behavior-cloning baseline from the pilot episode."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from check_dataset import CAMERAS, read_rows


MANEUVERS = ('follow', 'left', 'right', 'stop')
ACTIONS = ('steer', 'throttle', 'brake')


def features(dataset, row, previous):
    images = []
    for camera in CAMERAS:
        with Image.open(dataset / row['files'][camera]) as image:
            images.append(np.asarray(image.resize((12, 7), Image.Resampling.BOX), dtype=np.float32).reshape(-1) / 255)
    cloud = np.load(dataset / row['files']['lidar'], allow_pickle=False)
    obstacles = cloud[cloud[:, 2] > -1.9]
    occupancy, _, _ = np.histogram2d(obstacles[:, 0], obstacles[:, 1], bins=(16, 12), range=((-6, 34), (-15, 15)))
    nav, vehicle = row['navigation'], row['vehicle']
    prior_command = vehicle['previous_command']
    yaw = previous['odom']['yaw_rad']
    dx = row['odom']['x_m'] - previous['odom']['x_m']
    dy = row['odom']['y_m'] - previous['odom']['y_m']
    scalars = [vehicle['speed_mps'], vehicle['steer_left_deg'] / 40, vehicle['steer_right_deg'] / 40,
               vehicle['gear'], min(nav['target_distance_m'], 80) / 80,
               row['imu']['gyro_radps'][2], dx * math.cos(yaw) + dy * math.sin(yaw),
               -dx * math.sin(yaw) + dy * math.cos(yaw)]
    # A prior actuator command is observable; the current expert action is a label.
    commands = [float(nav['maneuver'] == maneuver) for maneuver in MANEUVERS]
    return np.concatenate((*images, np.log1p(occupancy).ravel(), scalars, commands,
                           [prior_command[key] for key in ACTIONS]))


def fit(dataset, output):
    if not (dataset / 'validation.json').exists():
        raise ValueError('Run check_dataset.py first')
    rows, labels = (read_rows(dataset, name) for name in ('samples.jsonl', 'labels.jsonl'))
    inputs = np.stack([features(dataset, row, rows[max(0, index - 1)]) for index, row in enumerate(rows)])
    targets = np.array([[label['expert_action'][name] for name in ACTIONS] for label in labels])
    # Chronological split plus a two-second buffer so adjacent images do not straddle the split.
    cut = round(len(rows) * 0.77)
    train_x, test_x = inputs[:cut - 20], inputs[cut:]
    train_y, test_y = targets[:cut - 20], targets[cut:]
    x_mean, x_scale = train_x.mean(axis=0), np.maximum(train_x.std(axis=0), 0.1)
    y_mean = train_y.mean(axis=0)
    train_x = (train_x - x_mean) / x_scale
    test_x = (test_x - x_mean) / x_scale
    regularization = 35.0
    gram = train_x @ train_x.T
    gram.flat[::len(gram) + 1] += regularization
    weights = train_x.T @ np.linalg.solve(gram, train_y - y_mean)
    limits = ([-1, 0, 0], [1, 1, 1])
    predicted = np.clip(test_x @ weights + y_mean, *limits)
    train_predicted = np.clip(train_x @ weights + y_mean, *limits)
    persistence = np.array([[row['vehicle']['previous_command'][key] for key in ACTIONS] for row in rows[cut:]])

    def mae(predicted, actual):
        return dict(zip(ACTIONS, np.mean(np.abs(predicted - actual), axis=0).tolist()))

    if not np.isfinite(predicted).all():
        raise ValueError('Nonfinite model predictions')
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'ridge_policy.npz').open('xb') as checkpoint:
        np.savez(checkpoint, weights=weights, x_mean=x_mean, x_scale=x_scale, y_mean=y_mean)
    metrics = {'model': 'offline RGB + LiDAR grid + vehicle state + odom + sparse nav ridge regression',
               'train_samples': len(train_y), 'same_route_holdout_samples': len(test_y),
               'holdout_first_frame': rows[cut]['frame'], 'regularization': regularization,
               'train_mae': mae(train_predicted, train_y), 'holdout_mae': mae(predicted, test_y),
               'holdout_constant_mean_mae': mae(y_mean, test_y), 'holdout_previous_action_mae': mae(persistence, test_y),
               'qualification': 'Same-route offline baseline only; no closed-loop driving claim.'}
    with (output / 'metrics.json').open('x') as file:
        json.dump(metrics, file, indent=2)
        file.write('\n')
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(fit(args.dataset, args.output), indent=2))
