"""Build a camera review pack for distinct Town15 OpenDRIVE stop-line IDs."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from audit_marking_geometry import ego_transform
from bev_policy import CAMERAS
from collect_semantic_sites import trajectory
from export_road_context import RoadContext
from project_road_camera import camera_projection, transform
from town15_fit_cache import atomic_json


CATALOG_KINDS = ('stop_line', 'crosswalk', 'direction_arrow', 'stop_slow_marking', 'traffic_control_signal')


def fingerprint(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def catalog_training(cache):
    """Count occurrences as well as distinct IDs and locate stop-line frames."""
    frames = np.load(cache/'frame.npy', mmap_mode='r')
    route_ids = np.load(cache/'route.npy', mmap_mode='r')
    by_kind = {kind:Counter() for kind in CATALOG_KINDS}
    occurrences = defaultdict(dict)
    with (cache/'reference.jsonl').open('rb') as stream:
        for index, line in enumerate(stream):
            if b'"id"' not in line:
                continue
            for item in json.loads(line):
                kind, identifier = item['kind'], item.get('id')
                if identifier is None or kind not in by_kind:
                    continue
                by_kind[kind][identifier] += 1
                if kind == 'stop_line':
                    occurrences[int(route_ids[index])].setdefault(int(frames[index]), []).append(identifier)
    return by_kind, occurrences


def camera_evidence(row, rig, candidates, scripted_poses=None):
    pose = row['label_pose']
    complete = 'pitch_deg' in pose and 'roll_deg' in pose
    if not complete and scripted_poses is None:
        return
    xyz = pose['xyz_m']
    if complete:
        world = transform(xyz, yaw_deg=math.degrees(pose['yaw_rad']),
                          pitch_deg=pose['pitch_deg'], roll_deg=pose['roll_deg'])
    else:
        world, _ = ego_transform(row, scripted_poses)
    for name in CAMERAS:
        if name not in row['files'] or abs(row['capture_times_s'][name] - row['sim_time_s']) > .003:
            continue
        projected = camera_projection(world, {}, rig[name], candidates)
        size = np.asarray(projected['image_size_px'])
        for feature in projected['features']:
            pixels = np.asarray(feature['points_px'])
            lengths = np.linalg.norm(np.diff(pixels, axis=0), axis=1)
            if not lengths.size or np.any(pixels.min(0) < 7) or np.any(pixels.max(0) > size - 8):
                continue
            length = float(lengths.sum())
            if length >= 24:
                yield feature['id'], {
                    'frame':row['frame'], 'camera':name, 'image':row['files'][name],
                    'pixels':feature['points_px'], 'projected_length_px':round(length, 1), 'ego_xyz_m':xyz,
                    'pitch_roll_source':'recorded_pose' if complete else 'nearest_scripted_pose',
                }


def best_views(candidates, count=3):
    candidates = sorted(candidates, key=lambda row: (row['camera'] == 'front',
                        -abs(row['projected_length_px'] - 98)), reverse=True)
    selected = []
    for row in candidates:
        if any(np.linalg.norm(np.subtract(row['ego_xyz_m'], other['ego_xyz_m'])) < 2.3 for other in selected):
            continue
        selected.append(row)
        if len(selected) == count:
            return selected
    return selected


def montage(path, identifier, rows, recording_paths):
    width, height = 480, 270
    result = Image.new('RGB', (2*width, len(rows)*(height + 24)), '#eef1f4')
    labels = ImageDraw.Draw(result)
    for i, shot in enumerate(rows):
        folder = recording_paths[shot['recording']]
        with Image.open(folder/shot['image']) as file:
            raw = file.convert('RGB')
        overlay = raw.copy()
        ImageDraw.Draw(overlay).line(list(map(tuple, shot['pixels'])), fill='#22bcff', width=3)
        raw.thumbnail((width, height))
        overlay.thumbnail((width, height))
        y = i*(height + 24)
        labels.text((8, y+6), f'{identifier}   {shot["recording"]}   {shot["frame"]}   {shot["camera"]}', fill='#182a3c')
        labels.text((width+8, y+6), 'OpenDRIVE control geometry', fill='#182a3c')
        result.paste(raw, (0,y+24))
        result.paste(overlay, (width,y+24))
    result.save(path, quality=94)


def harvest(args):
    context = RoadContext(args.map.read_text())
    cache = json.loads((args.cache/'manifest.json').read_text())
    if context.map_sha256 != cache['map_sha256']:
        raise ValueError('Training reference labels must use the selected Town15 map')
    objects = {item['id']:item for item in context.objects
               if item['kind'] == 'stop_line' and item['world'] is not None}
    train_counts, train_frames = catalog_training(args.cache)
    atomic_json(args.output/'training-object-counts.json', train_counts)
    recording_paths = {path.name:path for path in args.expert.glob('expert-*') if path.is_dir()}
    for folder in args.legacy:
        recording_paths[json.loads((folder/'manifest.json').read_text())['route']['id']] = folder
    heldout = {}
    examples = defaultdict(list)

    def sample(folder, names_by_frame, split):
        info = json.loads((folder/'manifest.json').read_text())
        route = info['route']['id']
        if info.get('map_sha256') not in (None, context.map_sha256):
            raise ValueError(f'Recording map differs for {route}')
        scripted = trajectory(info['site']) if split == 'test' else None
        counts = Counter()
        with (folder/'samples.jsonl').open() as stream:
            for line in stream:
                row = json.loads(line)
                identifiers = names_by_frame(row)
                counts.update(identifiers)
                targets = [(objects[key]['world'], {'id':key, 'geometry':'LineString'}) for key in identifiers]
                if targets:
                    for key, shot in camera_evidence(row, info['calibration'], targets, scripted):
                        examples[split, key].append({**shot, 'recording':route})
        return counts

    for index, frames in train_frames.items():
        route = cache['routes'][index]['route']
        sample(recording_paths[route], lambda row: frames.get(row['frame'], ()), 'train')
    for folder in sorted(args.heldout.glob('test-*')):
        audit = json.loads((args.heldout_audit/f'{folder.name}.json').read_text())
        visible = {row['frame']:[item['id'] for item in row['reference'] if item['kind'] == 'stop_line']
                   for row in audit}
        counts = sample(folder, lambda row: visible[row['frame']], 'test')
        recording_paths[folder.name] = folder
        heldout[folder.name] = {'frames':len(audit), 'stop_line_counts':counts,
                                'manifest_sha256':fingerprint(folder/'manifest.json'),
                                'samples_sha256':fingerprint(folder/'samples.jsonl')}
    if len(heldout) != 6 or sum(site['frames'] for site in heldout.values()) != 620:
        raise ValueError('Expected the six frozen Town15 sites and their 620 frames')
    held_ids = set().union(*(site['stop_line_counts'] for site in heldout.values()))
    if held_ids & train_counts['stop_line'].keys():
        raise ValueError('Training and held-out stop-line IDs overlap')
    atomic_json(args.output/'heldout-lock.json', {'map_sha256': context.map_sha256, 'sites':heldout})
    (args.output/'evidence').mkdir(exist_ok=True)
    catalog = []
    for identifier, obj in objects.items():
        split = 'test' if identifier in held_ids else 'train' if identifier in train_counts['stop_line'] else None
        shots = best_views(examples[split, identifier]) if split else []
        evidence = None
        if shots:
            evidence = f"evidence/{split}-{identifier.replace(':','-')}.jpg"
            montage(args.output/evidence, identifier, shots, recording_paths)
        catalog.append({'id':identifier, 'kind':'opendrive_control_line', 'road_id':obj['road_id'],
                        'geometry':'LineString', 'world':obj['world'].tolist(), 'source_name':obj['source_name'],
                        'archived_split':split, 'evidence':evidence, 'review_frames':shots,
                        'train_occurrences':train_counts['stop_line'][identifier],
                        'test_occurrences':sum(site['stop_line_counts'][identifier] for site in heldout.values())})
    atomic_json(args.output/'control-lines.json', {'map_sha256':context.map_sha256,
                'coordinates':'CARLA world xyz in metres', 'lines':catalog})
    print(json.dumps({'controls':len(catalog), 'archived_training_targets':len(train_counts['stop_line']),
                      'heldout_targets':len(held_ids), 'targets_with_camera_evidence':sum(bool(
                          line['review_frames']) for line in catalog)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('map', 'cache', 'expert', 'heldout', 'heldout-audit', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--legacy', type=Path, nargs='*', default=[])
    harvest(parser.parse_args())
