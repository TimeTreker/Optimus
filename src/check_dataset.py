"""Verify the sample/label contract and write one contact sheet from the episode."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


CAMERAS = ('front', 'left', 'right', 'rear')


def read_rows(dataset, name):
    with (dataset / name).open() as file:
        return [json.loads(line) for line in file]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def make_preview(dataset, row):
    preview = Image.new('RGB', (960, 565), '#171a1d')
    for offset, camera in enumerate(CAMERAS):
        x, y = (offset % 2) * 480, (offset // 2) * 270
        with Image.open(dataset / row['files'][camera]) as image:
            preview.paste(image, (x, y))
        draw = ImageDraw.Draw(preview)
        draw.rectangle((x + 7, y + 7, x + 70, y + 25), fill='#171a1d')
        draw.text((x + 13, y + 9), camera.upper(), fill='white')
    ImageDraw.Draw(preview).text((12, 546), f"Town15  |  Frame {row['frame']}  |  "
                                 f"{row['vehicle']['speed_mps'] * 3.6:.1f} km/h", fill='white')
    preview.save(dataset / 'preview.jpg', quality=90)


def verify(dataset):
    manifest = json.loads((dataset / 'manifest.json').read_text())
    samples, labels = (read_rows(dataset, file) for file in ('samples.jsonl', 'labels.jsonl'))
    require(manifest['status'] == 'complete' and manifest['arrived'] and not manifest['collision_events'],
            'The expert must finish the route with no recorded collision')
    require(manifest['map'].endswith('/Town15') and manifest['carla_client'] == manifest['carla_server'] == '1.0',
            'Expected matched CARLA 1.0 on Town15')
    require(len(manifest['route']['anchors']) == 4, 'Expected exactly four GNSS anchors')
    require(len(samples) == len(labels) == manifest['samples'] >= 80, 'Sample/label count mismatch')
    require(not any(file.suffix.lower() in {'.xodr', '.osm', '.pcd'} for file in dataset.rglob('*')),
            'The dataset must not contain a persistent driving map')
    sample_times = np.array([row['sim_time_s'] for row in samples])
    capture = manifest['capture']
    dropped = capture['dropped_frames']
    require(len(dropped) + len(samples) == capture['expected_frames'] and len(dropped) / capture['expected_frames'] <= 0.01,
            'More than one percent capture loss or inconsistent reported frame counts')
    frame_ids = np.array([row['frame'] for row in samples])
    frame_deltas = np.diff(frame_ids)
    require(set(frame_deltas) <= {2, 4} and np.allclose(np.diff(sample_times), frame_deltas / 20, atol=0.0005, rtol=0),
            'Irregular samples or a gap longer than 0.2 s')
    missing_interior = {frame for frame in range(frame_ids[0], frame_ids[-1], 2)} - set(frame_ids)
    require(missing_interior <= set(dropped), 'Unreported capture gap')
    offsets, points, controls = [], [], []
    for row, label in zip(samples, labels):
        frame = row['frame']
        require(frame == label['frame'] and 'expert_action' not in row, f'Label isolation failed at {frame}')
        require(set(row['capture_times_s']) == set(CAMERAS) | {'lidar', 'gnss', 'imu'}, f'Missing sensor on {frame}')
        offsets.extend(abs(timestamp - row['sim_time_s']) for timestamp in row['capture_times_s'].values())
        values = [label['expert_action'][key] for key in ('steer', 'throttle', 'brake')]
        require(all(math.isfinite(value) for value in values) and -1 <= values[0] <= 1
                and all(0 <= value <= 1 for value in values[1:]), f'Malformed control on {frame}')
        controls.append(values)
        for camera in CAMERAS:
            with Image.open(dataset / row['files'][camera]) as image:
                require(image.size == (480, 270) and image.mode == 'RGB', f'Invalid {camera} at {frame}')
                image.load()
        cloud = np.load(dataset / row['files']['lidar'], allow_pickle=False)
        require(cloud.ndim == 2 and cloud.shape[1] == 4 and len(cloud) >= 500
                and np.isfinite(cloud).all(), f'Invalid LiDAR cloud at {frame}')
        points.append(len(cloud))
    require(max(offsets) <= 0.003, 'Sensor/observation time mismatch')
    require(sum(label['future_trajectory'][-1]['valid'] for label in labels) > 60, 'Missing future trajectory labels')
    require(manifest['traveled_m'] >= 100 and manifest['final_speed_mps'] < 0.25
            and manifest['final_distance_m'] <= 4, 'Insufficient movement or final stop')
    commands = Counter(row['navigation']['maneuver'] for row in samples)
    require('stop' in commands and ('left' in commands or 'right' in commands), 'Sparse route cues were not exercised')
    require(samples[-1]['navigation']['target_anchor'] == 3, 'GNSS navigation did not reach the final route anchor')
    preview_row = max(samples, key=lambda row: row['vehicle']['speed_mps'])
    make_preview(dataset, preview_row)
    with Image.open(dataset / preview_row['files']['front']) as image:
        rgb = np.asarray(image, dtype=float)
    chroma = float(np.ptp(rgb, axis=2).mean())
    require(chroma > 4 and float(rgb.std()) > 16, 'Front RGB preview lacks color or image detail')
    report = {'status': 'passed', 'samples': len(samples), 'rgb_images': len(samples) * len(CAMERAS),
              'dropped_frames': dropped, 'max_gap_ms': float(np.diff(sample_times).max() * 1000),
              'median_lidar_points': float(np.median(points)), 'max_sensor_time_skew_ms': max(offsets) * 1000,
              'sample_rate_hz': (len(samples) - 1) / (sample_times[-1] - sample_times[0]),
              'command_counts': dict(commands), 'preview_mean_rgb_channel_range': chroma,
              'action_std': dict(zip(('steer', 'throttle', 'brake'), np.asarray(controls).std(axis=0).tolist()))}
    (dataset / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    print(json.dumps(verify(parser.parse_args().dataset), indent=2))
