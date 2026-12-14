"""Collect marking scenes on a supplemental town, with candidates for offline paint verification."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import carla
import numpy as np

from collect_marking_coverage import track
from collect_semantic_sites import WEATHER, angle, approach, record
from opendrive_features import traffic_objects


def line_options(road, xyz):
    origin = road.get_waypoint(carla.Location(*(float(x) for x in xyz)))
    if origin is None:
        return []
    segments = []
    for distance in np.arange(1.5, 9.3, .3):
        nearby = origin.next(float(distance))
        if not nearby:
            continue
        waypoint = min(nearby, key=lambda wp: abs(angle(wp.transform.rotation.yaw - origin.transform.rotation.yaw)))
        transform = waypoint.transform
        if abs(angle(transform.rotation.yaw - origin.transform.rotation.yaw)) > 18:
            continue
        center, right = transform.location, transform.get_right_vector()
        for fraction in (.82, .96):
            half = waypoint.lane_width * fraction / 2
            segments.append([[center.x - half * right.x, center.y - half * right.y, center.z - half * right.z + .035],
                             [center.x + half * right.x, center.y + half * right.y, center.z + half * right.z + .035]])
    return segments


def plan(text, name, requested):
    road = carla.Map(name, text)
    objects = list(traffic_objects(ET.fromstring(text)))
    grouped = {'stop_line':[], 'crosswalk':[]}
    for obj in objects:
        kind = obj['kind'] if obj['kind'] == 'crosswalk' else 'stop_line' if obj['source_name'] == 'Stencil_STOP' else None
        if kind is None or obj['world'] is None:
            continue
        center = obj['world'].mean(0)
        path = approach(road, center)
        if path is None or not (43 <= track(path).length <= 58):
            continue
        grouped[kind].append((obj['id'], center, path))
    rng = np.random.default_rng(32873)
    used, selected = [], []
    for kind, limit in zip(('stop_line','crosswalk'), requested, strict=True):
        for i in rng.permutation(len(grouped[kind])):
            if sum(site['target_kind'] == kind for site in selected) >= limit:
                break
            identifier, center, path = grouped[kind][i]
            if any(np.linalg.norm(center[:2] - previous[:2]) < 165. for previous in used):
                continue
            proposals = line_options(road, center) if kind == 'stop_line' else []
            if kind == 'stop_line' and not proposals:
                continue
            index = len(selected) + 1
            selected.append({'id':f'{name.lower()}-coverage-{index:02d}', 'split':'train', 'target_id':identifier,
                             'target_kind':kind, 'site_xyz_m':center.tolist(), 'path':path,
                             'weather':WEATHER[(index - 1) % len(WEATHER)], 'stop_line_proposals':proposals})
            used.append(center)
    if not selected:
        raise ValueError(f'No usable approaches in {name}')
    print('Supplemental approaches', dict(Counter(site['target_kind'] for site in selected)), flush=True)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--counts', type=int, nargs=2, default=(8,6))
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--drive', action='store_true')
    parser.add_argument('--site', action='append', default=[])
    parser.add_argument('--load-world', action='store_true')
    args = parser.parse_args()
    if min(args.counts) < 0 or not any(args.counts):
        parser.error('Choose at least one supplemental route')
    name, text = args.map.stem, args.map.read_text()
    fingerprint = hashlib.sha256(text.encode()).hexdigest()
    if not args.plan.exists():
        sites = plan(text, name, args.counts)
        with args.plan.open('x') as out:
            json.dump({'map_sha256':fingerprint, 'sites':sites}, out, indent=2)
    data = json.loads(args.plan.read_text())
    if data['map_sha256'] != fingerprint:
        raise ValueError('Supplemental plan map differs from capture map')
    if args.plan_only:
        return
    requested_sites = set(args.site)
    if requested_sites - {site['id'] for site in data['sites']}:
        raise ValueError('Unknown supplemental site')
    pending = [site for site in data['sites'] if (not requested_sites or site['id'] in requested_sites)
               and not (args.collection / 'train' / site['id'] / 'manifest.json').exists()]
    if not pending:
        return
    client = carla.Client(os.environ.get('CARLA_HOST', 'carla'), int(os.environ.get('CARLA_PORT', '2000')))
    client.set_timeout(120.)
    if client.get_server_version() != '1.0' or client.get_client_version() != '1.0':
        raise RuntimeError('Expected CARLA 1.0 on both ends')
    world = client.get_world()
    if world.get_map().name.rsplit('/', 1)[-1] != name and args.load_world:
        if world.get_settings().synchronous_mode:
            raise RuntimeError('Another client controls the simulator clock')
        world = client.load_world(name)
    if world.get_map().name.rsplit('/', 1)[-1] != name:
        raise RuntimeError(f'Expected running map {name}')
    record(world, client, args.collection, pending, fingerprint, 40., drive=args.drive)


if __name__ == '__main__':
    main()
