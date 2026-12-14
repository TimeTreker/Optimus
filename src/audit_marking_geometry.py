"""Select visibly supported Town15 marking vectors for a small fitting experiment."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from bev_policy import CAMERAS, X_RANGE, Y_RANGE
from bev_vector_targets import OpenDriveVectors, feature_records
from collect_semantic_sites import pose, trajectory
from export_road_context import RoadContext
from image_marking_targets import KINDS, camera_lidar_depth, draw_mask, image_marking_targets, road_image_rendered
from project_road_camera import camera_projection, transform


def ego_transform(row, site_trajectory):
    xyz, yaw = row['label_pose']['xyz_m'], row['label_pose']['yaw_rad']
    actual = row['label_pose']
    if 'roll_deg' in actual and 'pitch_deg' in actual:
        angles = (actual['roll_deg'], actual['pitch_deg'], np.rad2deg(yaw))
        return transform(xyz, roll_deg=angles[0], pitch_deg=angles[1], yaw_deg=angles[2]), angles
    error = site_trajectory[:, :2] - xyz[:2]
    delta = np.deg2rad(site_trajectory[:, 3]) - yaw
    candidates = np.linalg.norm(error, axis=1) + 2 * abs(np.arctan2(np.sin(delta), np.cos(delta)))
    rotation = pose(site_trajectory[np.argmin(candidates)]).rotation
    return transform(xyz, roll_deg=rotation.roll, pitch_deg=rotation.pitch, yaw_deg=np.rad2deg(yaw)), (
        rotation.roll, rotation.pitch, np.rad2deg(yaw))


def find_supported(directory, row, rig, site_trajectory, per_camera, full, objects):
    ego, angles = ego_transform(row, site_trajectory)
    position = row['label_pose']['xyz_m']
    row = {**row, 'ego_xyz_m': position, 'ego_rpy_deg': angles}
    cloud = np.load(directory / row['files']['lidar'], allow_pickle=False)
    accepted, views = {}, {}
    for camera, candidates in per_camera.items():
        calibration = rig[camera]
        with Image.open(directory / row['files'][camera]) as photo:
            image = np.array(photo.convert('RGB'))
        depth = camera_lidar_depth(cloud, rig['lidar'], calibration, image.shape[:2])
        if not road_image_rendered(image, depth):
            continue
        views[camera] = {'image': row['files'][camera], 'accepted': []}
        height, width = depth.shape
        for source in candidates:
            obj = objects[source]
            kind, world = obj['kind'], obj['world']
            polygon = kind == 'crosswalk'
            attrs = {'id': source, 'kind': kind, 'geometry': 'Polygon' if polygon else 'LineString'}
            projected = camera_projection(ego, {}, calibration, [(world, attrs)])['features']
            if len(projected) != 1:
                continue
            pixels = np.asarray(projected[0]['points_px'])
            if np.any(pixels.min(0) < 4) or np.any(pixels.max(0) > [width-5, height-5]):
                continue
            if polygon:
                pixels = np.vstack((pixels, pixels[0]))
            explicitly_reviewed = (kind == 'stop_line' and camera == 'front'
                                   and source == f'observed-stop:{directory.name}'
                                   and row['frame'] in obj.get('reviewed_camera_frames', ()))
            if explicitly_reviewed:
                gap = obj['image_rmse_px']
            else:
                supported, _, ids, _ = image_marking_targets(row, calibration, image, depth, [obj])
                if not ids:
                    continue
                outline = draw_mask(depth.shape, pixels, width=1)
                paint = supported[KINDS.index(kind)]
                if not outline.any() or not paint.any():
                    continue
                pixel_error = float(np.mean(distance_transform_edt(~paint)[outline]))
                reverse_error = float(np.mean(distance_transform_edt(~outline)[paint]))
                gap = max(pixel_error, reverse_error)
                if gap > (6. if polygon else 4.):
                    continue
            yaw = row['label_pose']['yaw_rad']
            c, s = np.cos(yaw), np.sin(yaw)
            xy = (world[:, :2] - position[:2]) @ np.array([[c, -s], [s, c]])
            same = [(index, np.linalg.norm(np.asarray(item['points']).mean(0) - xy.mean(0)))
                    for index, item in enumerate(full) if item['kind'] == kind]
            if not same:
                continue
            index, separation = min(same, key=lambda item: item[1])
            if separation > 1. or not (X_RANGE[0] < xy[:, 0].min() <= xy[:, 0].max() < X_RANGE[1]
                                      and Y_RANGE[0] < xy[:, 1].min() <= xy[:, 1].max() < Y_RANGE[1]):
                continue
            # Use exactly the evaluator's vertices while keeping the surveyed object elevation for the overlay.
            support = {'id': source, 'kind': kind, 'points_px': pixels.round(2).tolist(),
                       'outline_gap_px': round(gap, 2),
                       'reference': full[index], 'reference_index': index, 'camera': camera,
                       'world_z_m': float(np.mean(world[:, 2]))}
            if explicitly_reviewed:
                support['source'] = 'reviewed_camera_endpoints'
            views[camera]['accepted'].append(support)
            if index not in accepted or support['outline_gap_px'] < accepted[index]['outline_gap_px']:
                accepted[index] = support
    return accepted, views


def choose(examples, limit, negatives):
    positive = [example for example in examples if example['supported']]
    selected, seen = [], Counter()
    for _ in range(limit):
        if not positive:
            break
        def rank(example):
            supported = example['supported']
            return (sum(1 / (1 + seen[item['kind']]) for item in supported)
                    + sum(1 / (1 + 2 * seen[item['id']]) for item in supported),
                    -seen[example['site']], -min(item['outline_gap_px'] for item in supported))
        winner = max(positive, key=rank)
        selected.append(winner)
        seen.update([winner['site'], *(item['id'] for item in winner['supported']),
                     *(item['kind'] for item in winner['supported'])])
        positive.remove(winner)
    empty = [example for example in examples if not example['all_reference'] and 'front' in example['views']]
    for _ in range(min(negatives, len(empty))):
        winner = min(empty, key=lambda item: seen[item['site']])
        selected.append(winner)
        seen[winner['site']] += 1
        empty.remove(winner)
    return sorted(selected, key=lambda item: (item['site'], item['frame']))


def montage(path, directory, entries):
    tile_w, tile_h = 240, 155
    sheet = Image.new('RGB', (4 * tile_w, ((len(entries)+3)//4) * tile_h), '#f4f6fa')
    text = ImageDraw.Draw(sheet)
    for index, entry in enumerate(entries):
        view_name = entry['supported'][0]['camera'] if entry['supported'] else 'front'
        view = entry['views'][view_name]
        with Image.open(directory / entry['split'] / entry['site'] / view['image']) as image:
            display = image.convert('RGB')
        drawing = ImageDraw.Draw(display)
        for mark in view['accepted']:
            color = '#53adff' if mark['kind'] == 'stop_line' else '#f6cb43'
            drawing.line(list(map(tuple, mark['points_px'])), fill=color, width=3)
        display.thumbnail((tile_w-8, tile_h-22))
        x, y = index % 4 * tile_w, index // 4 * tile_h
        sheet.paste(display, (x+4, y))
        text.text((x+4, y+134), f"{entry['site']} · {entry['frame']} · {view_name}", fill='#182436')
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expand-training-views', action='store_true',
                        help='Audit all four cameras at a denser cadence on training sites')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    context = RoadContext(args.map.read_text())
    road = OpenDriveVectors(context, (X_RANGE, Y_RANGE))
    objects = {obj['id']:obj for obj in context.objects if obj['kind'] in KINDS and obj['world'] is not None}
    object_ids = list(objects)
    centers = np.stack([objects[key]['world'].mean(0) for key in object_ids])
    probe = json.loads(args.probe.read_text())
    grouped = defaultdict(lambda: defaultdict(dict))
    for view in probe['samples']:
        if view['split'] in ('train', 'validation') and view['site'] not in {'train-08', 'train-15'}:
            grouped[(view['split'], view['site'])][view['frame']][view['camera']] = view['accepted']
    sets = defaultdict(list)
    for (split, site), frames in sorted(grouped.items()):
        directory = args.collection / split / site
        manifest = json.loads((directory / 'manifest.json').read_text())
        if manifest['map_sha256'] != context.map_sha256 or manifest['label_pose_source'] != 'same-frame simulator ego transform':
            raise ValueError(f'Unverified map or pose provenance for {site}')
        rows = [json.loads(line) for line in (directory / 'samples.jsonl').read_text().splitlines()]
        simulated = trajectory(manifest['site'])
        expanded = split == 'train' and args.expand_training_views
        for index, row in enumerate(rows):
            if expanded:
                if index % 3:
                    continue
            elif row['frame'] not in frames:
                continue
            full = feature_records([item for item in road.features(rows, index) if item[0] in KINDS])
            if expanded:
                distance = np.linalg.norm(centers - row['label_pose']['xyz_m'], axis=1)
                nearby = [object_ids[i] for i in np.flatnonzero(distance < 36)] if full else []
                prior = dict.fromkeys(CAMERAS if full else ('front',), nearby)
            else:
                prior = frames[row['frame']]
            if full and not any(prior.values()):
                continue
            accepted, views = find_supported(directory, row, manifest['calibration'], simulated, prior, full, objects)
            if accepted or (not full and 'front' in views):
                sets[split].append({'site':site, 'split':split, 'frame':row['frame'], 'supported':list(accepted.values()),
                                    'unverified':[item for i, item in enumerate(full) if i not in accepted],
                                    'views':views, 'all_reference':full})
    train_counts = (104, 16) if args.expand_training_views else (44, 8)
    selected = {split:choose(sets[split], *counts) for split, counts in {
        'train':train_counts, 'validation':(18, 6)}.items()}
    totals = {}
    for split, entries in selected.items():
        totals[split] = dict(Counter(mark['kind'] for entry in entries for mark in entry['supported']))
        if any(totals[split].get(kind, 0) < 6 for kind in KINDS):
            raise ValueError(f'Insufficient visibly verified examples for {split}: {totals[split]}')
    images = selected['train'] + selected['validation']
    montage(args.output / 'label-audit.png', args.collection, images)
    with (args.output / 'audit.json').open('x') as stream:
        json.dump({'map_sha256':context.map_sha256, 'counts':totals, 'frames':selected,
                   'expanded_training_views':args.expand_training_views,
                   'alternates':{split:len(candidates) for split, candidates in sets.items()}},
                  stream, indent=2, allow_nan=False)
    print(json.dumps({'objects':totals, 'frames':{split:len(rows) for split, rows in selected.items()}}))


if __name__ == '__main__':
    main()
