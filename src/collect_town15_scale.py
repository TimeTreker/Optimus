"""Plan and resume physical, geographically separated Town15 recordings."""

import argparse
from collections import Counter, defaultdict, deque
from itertools import zip_longest
import json
from pathlib import Path
import shutil

import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.strtree import STRtree

from campus_route import connect
from collect import axes
from collect_marking_coverage import track
from collect_semantic_sites import SEPARATION_M, angle, record, walk
from export_road_context import RoadContext


WEATHER = ('ClearNoon', 'CloudyNoon', 'ClearSunset', 'WetNoon', 'CloudySunset')


def survey_plan(context, previous, reviews, maximum):
    protected = unary_union([track(site['path']) for site in previous if site['split'] != 'train'])
    if protected.is_empty:
        raise ValueError('Expected the existing Town15 validation and test paths')
    exclusion = protected.buffer(SEPARATION_M + 5.)
    kinds, points, elevations = [], [], []
    for item in [*context.objects, *reviews]:
        if item['kind'] in {'stop_line', 'crosswalk'} and item['world'] is not None:
            x, y, z = np.asarray(item['world']).mean(axis=0)
            kinds.append(item['kind'])
            points.append(Point(x, y))
            elevations.append(z)
    positions = STRtree(points)
    candidates = defaultdict(list)
    bins = set()
    for start in context.map.generate_waypoints(18.):
        location = start.transform.location
        if start.is_junction or exclusion.intersects(Point(location.x, location.y)):
            continue
        turns = walk(start, 'next', 42)
        if len(turns) < 38:
            continue
        transforms = [waypoint.transform for waypoint in [start, *turns]]
        path = [[*axes(pose.location), pose.rotation.yaw, pose.rotation.pitch, pose.rotation.roll]
                for pose in transforms]
        curve = track(path)
        if curve.length < 72. or exclusion.intersects(curve):
            continue
        if any(abs(angle(b[3] - a[3])) > 28. for a, b in zip(path, path[1:])):
            continue
        x, y, z, yaw, _, _ = path[len(path)//2]
        cell = (round(x/24.), round(y/24.), round(z/3.), round((yaw % 360)/45.) % 8)
        if cell in bins:
            continue
        bins.add(cell)
        hits = Counter(kinds[index] for index in positions.query(curve, predicate='dwithin', distance=10.)
                       if abs(elevations[index]-z) < 3.5)
        if hits:
            category = min(hits, key=lambda name: (name != 'stop_line', -hits[name]))
        else:
            category = 'road'
        region = (round(x/175.), round(y/175.))
        candidates[category, region].append({'split':'train', 'target_kind':category, 'nearby_marks':dict(hits),
                                             'path':path, 'distance_to_frozen_sites_m':round(curve.distance(protected),2)})
    groups = defaultdict(deque)
    for (kind, _), routes in sorted(candidates.items()):
        groups[kind].append(deque(sorted(routes, key=lambda route: -sum(route['nearby_marks'].values()))))

    paths = []
    categories = ('stop_line', 'crosswalk', 'road', 'crosswalk', 'stop_line', 'road')
    while any(groups.values()):
        for kind in categories:
            if groups[kind]:
                region = groups[kind].popleft()
                paths.append(region.popleft())
                if region:
                    groups[kind].append(region)
    if not paths:
        raise ValueError('No Town15 driving routes outside the held-out area')
    sites = []
    for repeat in range(len(WEATHER)):
        for index, route in enumerate(paths):
            sites.append({**route, 'id':f't15-scale-{len(sites)+1:04d}', 'drive_path':index+1,
                          'weather':WEATHER[(index+repeat) % len(WEATHER)]})
            if len(sites) == maximum:
                return sites, len(paths)
    return sites, len(paths)


def collect(args, plan, signal_ids):
    client, world = connect(args.host, args.port)
    road = world.get_map()
    if road.to_opendrive() != args.map.read_text():
        raise ValueError('The running Town15 map differs from the recorded data')
    print(json.dumps({'carla':client.get_server_version(), 'map':road.name, 'map_sha256':plan['map_sha256']}), flush=True)
    args.capture.mkdir(parents=True, exist_ok=True)
    args.capture.joinpath('train').mkdir(exist_ok=True)
    rejected = set()
    if args.failed_sites is not None and args.failed_sites.is_file():
        rejected.update(args.failed_sites.read_text().splitlines())
    accepted, completed_sites = 0, set()
    for site in plan['sites']:
        path = args.capture / 'train' / site['id'] / 'manifest.json'
        if not path.is_file():
            continue
        meta = json.loads(path.read_text())
        if (meta['site'] != site or meta['map_sha256'] != plan['map_sha256'] or meta['status'] != 'complete'
                or meta['recording_motion'] != 'physics-vehicle-pid'):
            raise ValueError(f'Incompatible completed capture {path}')
        completed_sites.add(site['id'])
        if not meta['collision_events']:
            accepted += meta['samples']
    print(json.dumps({'resuming_frames':accepted,'completed_routes':len(completed_sites)}),flush=True)
    completed, failed, failures_in_a_row = 0, 0, 0
    for site in plan['sites']:
        if accepted >= args.frames:
            break
        if site['id'] in completed_sites:
            continue
        folder = args.capture / 'train' / site['id']
        manifest = folder / 'manifest.json'
        if not manifest.is_file():
            if site['id'] in rejected:
                continue
            if shutil.disk_usage(args.capture).free < args.min_free_gib * 1024**3:
                raise RuntimeError(f'Free space fell below {args.min_free_gib} GiB')
            if args.new_routes and completed >= args.new_routes:
                break
            try:
                record(world, client, args.capture, [site], plan['map_sha256'], args.max_wall_hz, drive=True,
                       signal_ids=signal_ids)
            except RuntimeError as error:
                if 'waiting for the simulator' in str(error) or 'Connection refused' in str(error):
                    raise
                failed += 1
                failures_in_a_row += 1
                print(json.dumps({'failed':site['id'], 'error':str(error)}), flush=True)
                if args.failed_sites is not None and (
                        'No streamed road surface' in str(error) or 'Physical vehicle reached only' in str(error)):
                    with args.failed_sites.open('a') as rejected_log:
                        rejected_log.write(site['id'] + '\n')
                if failures_in_a_row >= 5:
                    raise RuntimeError('Five consecutive Town15 routes failed') from error
                continue
            completed += 1
            failures_in_a_row = 0
        meta = json.loads(manifest.read_text())
        if (meta['site'] != site or meta['map_sha256'] != plan['map_sha256'] or meta['status'] != 'complete'
                or meta['recording_motion'] != 'physics-vehicle-pid'):
            raise ValueError(f'Incompatible completed capture {manifest}')
        if not meta['collision_events']:
            accepted += meta['samples']
        print(json.dumps({'route':site['id'], 'collision_free_frames':accepted, 'target_frames':args.frames}), flush=True)
    print(json.dumps({'collision_free_frames':accepted, 'new_routes':completed, 'failed_routes':failed,
                      'target_reached':accepted >= args.frames}), flush=True)
    if accepted < args.frames and not args.new_routes:
        raise RuntimeError('The route plan finished before the requested frame count')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--existing-sites', type=Path, required=True)
    parser.add_argument('--reviewed-markings', type=Path, nargs='*', default=[])
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--coverage-plan', type=Path, help='Coverage order and supplementary routes for this map')
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--max-routes', type=int, default=760)
    parser.add_argument('--frames', type=int, default=100000)
    parser.add_argument('--new-routes', type=int, default=0, help='Limit new routes in this run for a pilot')
    parser.add_argument('--failed-sites', type=Path, help='Keep track of approaches rejected by the road or driving checks')
    parser.add_argument('--min-free-gib', type=int, default=12)
    parser.add_argument('--host', default='carla')
    parser.add_argument('--port', type=int, default=2000)
    parser.add_argument('--max-wall-hz', type=float, default=40.)
    args = parser.parse_args()
    if not args.plan_only and args.capture is None:
        parser.error('A capture directory is required for live recording')
    context = RoadContext(args.map.read_text())
    prior = json.loads(args.existing_sites.read_text())
    if prior['map_sha256'] != context.map_sha256:
        raise ValueError('The frozen sites belong to a different Town15 map')
    if args.plan.is_file():
        plan = json.loads(args.plan.read_text())
        if plan['map_sha256'] != context.map_sha256:
            raise ValueError('The existing plan belongs to a different Town15 map')
    else:
        reviewed = [json.loads(path.read_text()) for path in args.reviewed_markings]
        if any(report['map_sha256'] != context.map_sha256 for report in reviewed):
            raise ValueError('Reviewed markings belong to a different Town15 map')
        sites, distinct = survey_plan(context, prior['sites'], [mark for report in reviewed for mark in report['marks']],
                                      args.max_routes)
        plan = {'map_sha256':context.map_sha256, 'split_separation_m':SEPARATION_M, 'distinct_paths':distinct,
                'sites':sites}
        with args.plan.open('x') as output:
            json.dump(plan, output, separators=(',', ':'), allow_nan=False)
    if not args.plan_only:
        coverage_path = args.coverage_plan or args.plan.with_name('road-gap-routes.json')
        junction_path = args.plan.with_name('junction-gap-routes.json')
        empty = {'map_sha256':plan['map_sha256'],'priority':[],'new_sites':[]}
        road = json.loads(coverage_path.read_text()) if coverage_path.is_file() else empty
        junction = json.loads(junction_path.read_text()) if junction_path.is_file() else empty
        if road['map_sha256'] != plan['map_sha256'] or junction['map_sha256'] != plan['map_sha256']:
            raise ValueError('A coverage supplement belongs to another map')
        if road['priority'] or junction['priority']:
            sites = {site['id']:site for site in [*plan['sites'],*road['new_sites'],*junction['new_sites']]}
            prefix = junction.get('distinct_junctions_first',0)
            remaining = [site for pair in zip_longest(road['priority'],junction['priority'][prefix:])
                         for site in pair if site is not None]
            first = list(dict.fromkeys([*junction['priority'][:prefix],*remaining]))
            prioritized = set(first)
            order = [*first,*(site for site in sites if site not in prioritized)]
            plan['sites'] = [sites[site] for site in order]
    print(json.dumps({'sites':len(plan['sites']), 'distinct_paths':plan['distinct_paths'],
                      'route_types':Counter(site['target_kind'] for site in plan['sites'])}), flush=True)
    if not args.plan_only:
        collect(args, plan, tuple(signal['id'] for signal in context.signals if signal['kind'] == 'traffic_light'))


if __name__ == '__main__':
    main()
