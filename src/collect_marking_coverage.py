"""Record new Town15 marking approaches while preserving the frozen validation and test sites."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union

from campus_route import connect
from collect_semantic_sites import SEPARATION_M, WEATHER, approach, record
from export_road_context import RoadContext


def track(path):
    return LineString(np.asarray(path)[:, :2])


def candidates(context, historical_sites, previous_labels):
    protected = unary_union([track(site['path']) for site in historical_sites if site['split'] != 'train'])
    previous = unary_union([track(site['path']) for site in historical_sites if site['split'] == 'train'])
    known = {site['target_id'] for site in historical_sites} | previous_labels
    choices = {}
    for feature in context.objects:
        geometry, kind, tag = feature['world'], feature['kind'], feature['id']
        if tag in known or kind not in {'stop_line', 'crosswalk'} or geometry is None:
            continue
        center = geometry.mean(0)
        path = approach(context.map, center)
        if not path:
            continue
        curve = track(path)
        if not (42 <= curve.length <= 60) or curve.distance(protected) < SEPARATION_M:
            continue
        separation = curve.distance(previous)
        if separation < 12:
            continue
        span = float(np.max(np.linalg.norm(geometry[:, None, :2] - geometry[None, :, :2], axis=-1)))
        choices[tag] = (kind, center, path, curve, separation, span)
    return choices, protected


def make_plan(context, old, previous_labels, count):
    options, protected = candidates(context, old['sites'], previous_labels)
    available = Counter(value[0] for value in options.values())
    used, chosen = [], []
    while options and len(chosen) < count:
        want = 'stop_line' if len(chosen) % 3 != 2 else 'crosswalk'
        def rank(entry):
            key, (kind, center, path, curve, separation, span) = entry
            spacing = min((curve.distance(other) for other in used), default=200.)
            return (kind == want, kind == 'stop_line' and span >= 4.8,
                    min(110., spacing) + min(110., separation), key)
        tag, (kind, center, path, curve, separation, span) = max(options.items(), key=rank)
        index = len(chosen) + 1
        chosen.append({'id':f'coverage-{index:02d}', 'split':'train', 'target_id':tag,
                       'target_kind':kind, 'site_xyz_m':center.tolist(), 'nearby_types':[kind],
                       'target_span_m':round(span, 2), 'distance_to_frozen_sites_m':round(curve.distance(protected), 2),
                       'distance_to_previous_training_m':round(separation, 2), 'path':path,
                       'weather':WEATHER[(index - 1) % len(WEATHER)]})
        used.append(curve)
        options = {key:item for key,item in options.items() if key != tag and item[3].distance(curve) >= 20}
    if not chosen:
        raise ValueError('No additional marking approaches satisfy the geographic split')
    print('Eligible primary targets:', dict(available), 'selected:', dict(Counter(site['target_kind'] for site in chosen)),
          flush=True)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--base-audit', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--sites', type=int, default=18)
    parser.add_argument('--max-wall-hz', type=float, default=38.)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--site', action='append', default=[])
    parser.add_argument('--drive', action='store_true')
    args = parser.parse_args()
    if args.sites < 1 or args.max_wall_hz <= 0:
        parser.error('Site count and capture rate must be positive')
    context = RoadContext(args.map.read_text())
    old = json.loads((args.collection / 'sites.json').read_text())
    audit = json.loads(args.base_audit.read_text())
    if not (context.map_sha256 == old['map_sha256'] == audit['map_sha256']):
        raise ValueError('Map, frozen sites, and training audit disagree')
    if not args.plan.exists():
        old_ids = {mark['id'] for rows in audit['frames'].values() for row in rows for mark in row['supported']}
        sites = make_plan(context, old, old_ids, args.sites)
        with args.plan.open('x') as out:
            json.dump({'map_sha256':context.map_sha256, 'split_separation_m':SEPARATION_M, 'sites':sites},
                      out, indent=2, allow_nan=False)
    plan = json.loads(args.plan.read_text())
    if plan['map_sha256'] != context.map_sha256:
        raise ValueError('Capture plan has a different map')
    if args.plan_only:
        return
    requested = set(args.site)
    sites = plan['sites']
    if requested - {site['id'] for site in sites}:
        raise ValueError('Unknown site in collection request')
    pending = [site for site in sites if (not requested or site['id'] in requested)
               and not (args.collection / 'train' / site['id'] / 'manifest.json').exists()]
    if pending:
        client, world = connect()
        if world.get_map().name.rsplit('/', 1)[-1] != 'Town15':
            raise RuntimeError('Expected the running CARLA world to be Town15')
        record(world, client, args.collection, pending, context.map_sha256, args.max_wall_hz, drive=args.drive)


if __name__ == '__main__':
    main()
