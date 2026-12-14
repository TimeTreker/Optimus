"""Check synchronized Town15 driving captures and prepare RGB evidence by element ID."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString
from shapely.ops import unary_union

from bev_policy import CAMERAS
from export_road_context import RoadContext
from prepare_town15_paint_audit import fingerprint
from project_road_camera import camera_projection, transform
from town15_fit_cache import atomic_json


SIZE = (480, 270)
KINDS = {
    'crosswalk': ('Polygon', 'Crosswalk'),
    'direction_arrow': ('Polygon', 'Direction arrow'),
    'stop_slow_marking': ('Polygon', 'STOP / SLOW word'),
    'traffic_control_signal': ('Point', 'Traffic light'),
    'verify_paint_near_control': ('LineString', 'Look for painted stop line'),
    'find_paint_near_stop_stencil': ('Polygon', 'Look for painted stop line near STOP'),
}


def read_frozen_test(root, lock):
    traces = []
    for route, record in lock['sites'].items():
        folder = root/route
        if (fingerprint(folder/'manifest.json') != record['manifest_sha256']
                or fingerprint(folder/'samples.jsonl') != record['samples_sha256']):
            raise ValueError(f'Frozen test recording changed: {route}')
        rows = [json.loads(line) for line in (folder/'samples.jsonl').read_text().splitlines()]
        traces.append(LineString([row['label_pose']['xyz_m'][:2] for row in rows]))
    if len(traces) != 6:
        raise ValueError('Expected six frozen Town15 sites')
    return unary_union(traces)


def check_route(directory, context, frozen, keepout):
    manifest = json.loads((directory/'manifest.json').read_text())
    frames = [json.loads(line) for line in (directory/'samples.jsonl').read_text().splitlines()]
    status = (manifest['status'] == 'complete' and manifest['arrived'] and not manifest['collision_events'])
    if (not status or manifest['map_sha256'] != context.map_sha256 or manifest['route']['coverage_split'] != 'train'
            or len(frames) != manifest['samples'] or len(frames) < 80):
        raise ValueError(f'Incomplete or incompatible driving capture: {directory.name}')
    trajectory = LineString([row['label_pose']['xyz_m'][:2] for row in frames])
    gap = trajectory.distance(frozen)
    if gap < keepout:
        raise ValueError(f'{directory.name} entered the frozen evaluation buffer')
    packet_names = {*CAMERAS, 'lidar'}
    timestamps = [row['sim_time_s'] for row in frames]
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError(f'Unordered camera frames in {directory.name}')
    delta_max = 0.
    point_count = 0
    for row in frames:
        stamps = row['capture_times_s']
        if not packet_names <= stamps.keys() or not packet_names <= row['files'].keys():
            raise ValueError(f'Incomplete sensor packet in {directory.name}:{row["frame"]}')
        delta_max = max(delta_max, *(abs(stamps[name] - row['sim_time_s']) for name in packet_names))
        for name in CAMERAS:
            with Image.open(directory/row['files'][name]) as image:
                if image.size != SIZE or image.mode != 'RGB':
                    raise ValueError(f'Unexpected RGB frame {directory.name}:{row["frame"]}/{name}')
                image.load()
        cloud = np.load(directory/row['files']['lidar'], allow_pickle=False)
        if cloud.ndim != 2 or cloud.shape[1] != 4 or not len(cloud) or not np.isfinite(cloud).all():
            raise ValueError(f'Invalid LiDAR frame {directory.name}:{row["frame"]}')
        point_count += len(cloud)
    if delta_max > .003:
        raise ValueError(f'Camera or LiDAR frame mismatch in {directory.name}')
    return frames, manifest, {'frames':len(frames), 'camera_images':4 * len(frames), 'lidar_clouds':len(frames),
                              'lidar_points':point_count, 'max_sync_error_s':delta_max,
                              'distance_to_frozen_test_m':round(gap, 3), 'capture_fps':manifest['sample_hz'],
                              'traveled_m':manifest['traveled_m']}


def candidate_features(site, objects, signals, signal_heads):
    entries = {}
    for candidate in site['new_candidate_elements'] + site['camera_review_candidates']:
        key, kind = candidate['id'], candidate['candidate_kind']
        source = 'opendrive_object'
        if kind == 'traffic_control_signal':
            record = signal_heads.get(key)
            housings = [] if record is None else [center for center, extent in zip(
                record['centers_world_m'], record['extents_m'], strict=True)
                if .52 <= extent[2] <= .95 and 0 < min(extent[:2]) <= max(extent[:2]) <= .65]
            world = np.asarray(housings or [signals[key]['world']])
            source = 'carla_light_housing' if housings else 'opendrive_surface_anchor'
        else:
            world = objects[key.removeprefix('paint-near:')]['world']
        geometry, _ = KINDS[kind]
        entries[key] = (world, {'id':key, 'geometry':geometry, 'candidate_kind':kind, 'projection_source':source})
    return entries


def opportunities(rows, manifest, features, stride):
    shots = {key:[] for key in features}
    for row in rows[::stride]:
        pose = row['label_pose']
        xyz = pose['xyz_m']
        ego = transform(xyz, yaw_deg=math.degrees(pose['yaw_rad']),
                        pitch_deg=pose['pitch_deg'], roll_deg=pose['roll_deg'])
        relevant = [item for item in features.values() if np.linalg.norm(item[0].mean(0) - xyz) <= 37.]
        for camera in CAMERAS:
            camera_data = manifest['calibration'][camera]
            result = camera_projection(ego, {}, camera_data, relevant)
            for annotation in result['features']:
                pixels = np.asarray(annotation['points_px'])
                span = np.ptp(pixels, axis=0)
                if np.any(pixels.min(0) < 5) or np.any(pixels.max(0) > np.asarray(SIZE) - 6):
                    continue
                kind = annotation['candidate_kind']
                if annotation['geometry'] == 'Point':
                    distance = float(np.linalg.norm(features[annotation['id']][0][0] - xyz))
                    rank = -abs(distance - 11.) / 8.
                else:
                    if span.max() < 17 or (annotation['geometry'] == 'Polygon' and span.prod() < 60):
                        continue
                    rank = -abs(math.log(float(span.max() / 85)))
                rank += .35 if camera == 'front' else 0.
                shots[annotation['id']].append({
                    'frame':row['frame'], 'camera':camera, 'image':row['files'][camera],
                    'pixels':annotation['points_px'], 'rank':round(rank, 6), 'ego_xyz_m':xyz,
                    'shape':annotation['geometry'], 'candidate_kind':kind, 'projection_source':annotation['projection_source'],
                })
    selected = {}
    for identifier, views in shots.items():
        selected[identifier] = []
        for shot in sorted(views, key=lambda item:item['rank'], reverse=True):
            if any(np.linalg.norm(np.subtract(shot['ego_xyz_m'], other['ego_xyz_m'])) < 2.8
                   for other in selected[identifier]):
                continue
            selected[identifier].append(shot)
            if len(selected[identifier]) == 3:
                break
    return selected


def write_sheets(output, records, captures):
    """Show one original crop and its projected reference per candidate."""
    evidence = output/'evidence'
    evidence.mkdir(exist_ok=True)
    visible = [item for item in records if item['shots']]
    for batch in range(0, len(visible), 6):
        group = visible[batch:batch+6]
        filename = f'candidates-{batch//6+1:02d}.jpg'
        image = Image.new('RGB', (960, 160 * len(group)), '#e8eef5')
        label = ImageDraw.Draw(image)
        for index, record in enumerate(group):
            record['evidence_sheet'] = f'evidence/{filename}'
            record['evidence_row'] = index + 1
            shot = record['shots'][0]
            folder = captures/record['route']
            with Image.open(folder/shot['image']) as raw:
                rgb = raw.convert('RGB')
            overlay = rgb.copy()
            draw = ImageDraw.Draw(overlay)
            coordinates = [tuple(pixel) for pixel in shot['pixels']]
            if shot['shape'] == 'Point':
                x, y = coordinates[0]
                draw.ellipse((x-5, y-5, x+5, y+5), outline='#42c8ff', width=2)
            else:
                if shot['shape'] == 'Polygon':
                    coordinates.append(coordinates[0])
                draw.line(coordinates, fill='#42c8ff', width=2)
            pixels = np.asarray(coordinates)
            center = pixels.mean(0)
            # Keep nearby road context and the signal mast in the original and projected views.
            width = min(480, max(240, int(np.ptp(pixels[:,0])) + 68))
            height = min(270, max(124, int(np.ptp(pixels[:,1])) + 50))
            left = int(np.clip(center[0]-width/2, 0, 480-width))
            top = int(np.clip(center[1]-height/2, 0, 270-height))
            crop = (left, top, left+width, top+height)
            for column, base in enumerate((rgb, overlay)):
                panel = base.crop(crop)
                panel.thumbnail((480, 136))
                image.paste(panel, (column*480, 160*index + 21))
            label.text((8, 160*index+6), f'{record["id"]}  {KINDS[record["candidate_kind"]][1]}  '
                       f'{record["route"].rsplit("-", 1)[-1]}/{shot["frame"]}', fill='#162d46')
            source = 'CARLA signal housing' if shot['projection_source'] == 'carla_light_housing' else 'OpenDRIVE candidate overlay'
            label.text((488, 160*index+6), source, fill='#162d46')
        image.save(evidence/filename, quality=92)


def audit(args):
    run = args.run
    context = RoadContext(args.map.read_text())
    plan = json.loads((run/'plan.json').read_text())
    lock = json.loads((run/'heldout-lock.json').read_text())
    if {context.map_sha256, plan['map_sha256'], lock['map_sha256']} != {context.map_sha256}:
        raise ValueError('Expected the same Town15 map for route plan and audit')
    frozen = read_frozen_test(args.heldout, lock)
    captures = run/'captures/train'
    objects = {item['id']:item for item in context.objects if item['world'] is not None}
    signals = {item['id']:item for item in context.signals if item['kind'] == 'traffic_light'}
    geometry_file = run/'signal-heads.json'
    signal_geometry = json.loads(geometry_file.read_text()) if geometry_file.is_file() else None
    if signal_geometry is not None and signal_geometry['map_sha256'] != context.map_sha256:
        raise ValueError('Signal actor geometry belongs to another CARLA map')
    heads = signal_geometry['signal_heads'] if signal_geometry else {}
    records, recorded, missing = [], {}, []
    for site in plan['sites']:
        directory = captures/site['expert_route_id']
        if not (directory/'manifest.json').is_file():
            missing.append(site['id'])
            continue
        rows, info, integrity = check_route(directory, context, frozen, plan['split_separation_m'])
        if info['route']['id'] != site['expert_route_id']:
            raise ValueError(f'Route identity differs in {directory}')
        recorded[site['id']] = integrity
        pool = candidate_features(site, objects, signals, heads)
        for identifier, shots in opportunities(rows, info, pool, args.stride).items():
            _, item = pool[identifier]
            records.append({'id':identifier, 'route':directory.name, 'candidate_kind':item['candidate_kind'],
                            'shots':shots, 'evidence_status':'ready_for_camera_review' if shots else 'no_clear_projection'})
        print(json.dumps({'route':site['id'], **integrity}), flush=True)
    records.sort(key=lambda item:(item['candidate_kind'], item['route'], item['id']))
    write_sheets(run, records, captures)
    result = {'map_sha256':context.map_sha256, 'heldout_sites':sorted(lock['sites']),
              'requested_routes':len(plan['sites']), 'verified_routes':recorded, 'missing_routes':missing,
              'minimum_distance_to_frozen_m':min((row['distance_to_frozen_test_m'] for row in recorded.values()),
                                                default=None),
              'camera_projection_status':Counter(item['evidence_status'] for item in records),
              'camera_images':sum(row['camera_images'] for row in recorded.values()),
              'lidar_clouds':sum(row['lidar_clouds'] for row in recorded.values()), 'candidates':records}
    atomic_json(run/'capture-audit.json', result)
    print(json.dumps({key:value for key,value in result.items() if key not in ('candidates','verified_routes')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'map', 'heldout'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--stride', type=int, default=3)
    options = parser.parse_args()
    if options.stride < 1:
        parser.error('Frame stride must be positive')
    audit(options)
