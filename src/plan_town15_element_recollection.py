"""Prepare real-driving Town15 routes for new traffic-element instances."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from agents.navigation.global_route_planner import GlobalRoutePlanner
import carla
import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from collect_semantic_sites import SEPARATION_M, WEATHER
from collect_supplemental_markings import line_options
from collect_town15_expert import project_path, protected_route_geometry, route_path, task_for
from export_road_context import RoadContext
from plan_town15_driving_coverage import approaches
from prepare_town15_paint_audit import fingerprint
from town15_fit_cache import atomic_json


KEEP_OUT_M = SEPARATION_M + 5
NEARBY_M = 12.
WEIGHTS = {'verify_paint_near_control':3., 'find_paint_near_stop_stencil':3., 'crosswalk':2.5,
           'direction_arrow':1.6, 'stop_slow_marking':1.4, 'traffic_control_signal':1.2}


def inventory(context, training, held_ids):
    for obj in context.objects:
        identifier, world, name = obj['id'], obj['world'], obj['source_name']
        if world is None or identifier in held_ids:
            continue
        if obj['kind'] == 'stop_line':
            yield identifier, 'verify_paint_near_control', world.mean(0), training['stop_line'].get(identifier, 0)
        elif obj['kind'] == 'crosswalk':
            yield identifier, 'crosswalk', world.mean(0), training['crosswalk'].get(identifier, 0)
        elif name.startswith('Stencil_Arrow'):
            yield identifier, 'direction_arrow', world.mean(0), training['direction_arrow'].get(identifier, 0)
        elif name in ('Stencil_STOP', 'Stencil_SLOW'):
            yield identifier, 'stop_slow_marking', world.mean(0), training['stop_slow_marking'].get(identifier, 0)
            if name == 'Stencil_STOP':
                yield f'paint-near:{identifier}', 'find_paint_near_stop_stencil', world.mean(0), 0
    for signal in context.signals:
        if signal['kind'] == 'traffic_light' and signal['id'] not in held_ids:
            yield signal['id'], 'traffic_control_signal', np.asarray(signal['world']), training[
                'traffic_control_signal'].get(signal['id'], 0)


def freeze_protected(args, context, catalog, lock):
    protected = protected_route_geometry(context.map, GlobalRoutePlanner(context.map, 2.),
                                         catalog, args.closed_loop, args.navigation_osm)
    paths = []
    for route, evidence in lock['sites'].items():
        folder = args.heldout/route
        if (fingerprint(folder/'manifest.json') != evidence['manifest_sha256']
                or fingerprint(folder/'samples.jsonl') != evidence['samples_sha256']):
            raise ValueError(f'Frozen recording changed: {route}')
        samples = [json.loads(line) for line in (folder/'samples.jsonl').read_text().splitlines()]
        paths.append(LineString([row['label_pose']['xyz_m'][:2] for row in samples]))
    return unary_union([protected, *paths]), unary_union(paths)


def banned_lanes(coverage):
    roads = {row['road_id'] for row in coverage.get('physically_unavailable_roads', ())}
    spans = defaultdict(list)
    for row in coverage.get('physically_unavailable_lane_intervals', ()):
        key = row['road_id'], row['section_id'], row['lane_id']
        spans[key].append(row['s_m'])
    return roads, spans


def near_target_on_path(context, center, kind):
    if kind != 'traffic_control_signal':
        return center
    # Lamps can stand above their driving surface. Search at the nearby lane height.
    wp = context.map.get_waypoint(carla.Location(*map(float, center)))
    if wp is None:
        return center
    return np.array([*center[:2], wp.transform.location.z])


def choose_routes(context, candidates, protected, held_sites, coverage, reviewed, limit):
    roads, spans = banned_lanes(coverage)
    review_points = [Point(np.asarray(item['world'])[:, :2].mean(0)) for item in reviewed]
    eligible = []
    for identifier, kind, center, seen in candidates:
        point = Point(center[:2])
        if point.distance(protected) < KEEP_OUT_M or (seen and kind == 'verify_paint_near_control'):
            continue
        if kind == 'find_paint_near_stop_stencil' and any(point.distance(known) < 13. for known in review_points):
            continue
        search = near_target_on_path(context, center, kind)
        for _, path, curve in approaches(context.map, search):
            if curve.distance(protected) < KEEP_OUT_M:
                continue
            try:
                waypoints = project_path(context.map, {'id':identifier, 'path':path})
            except ValueError:
                continue
            if any(wp.road_id in roads or any(a <= wp.s <= b for a, b in spans[
                    wp.road_id, wp.section_id, wp.lane_id]) for wp in waypoints):
                continue
            trace = route_path(waypoints)
            if trace.distance(protected) < KEEP_OUT_M:
                continue
            approach_m = trace.project(point)
            if not 14. <= approach_m <= trace.length - 10.:
                continue
            nearby = {}
            for key, other_kind, other, previous in candidates:
                if ((previous and other_kind == 'verify_paint_near_control') or key.startswith('paint-near:')
                        or np.linalg.norm(center[:2] - other[:2]) > 54
                        or abs(center[2] - other[2]) > 8.):
                    continue
                position = Point(other[:2])
                if trace.distance(position) <= NEARBY_M and position.distance(protected) >= SEPARATION_M:
                    nearby[key] = other_kind, previous
            nearby[identifier] = kind, seen
            eligible.append((identifier, kind, center, trace, waypoints, nearby))
    selected, used_features, used_paths = [], set(), []
    primary_classes = Counter()
    opportunities = {key for row in eligible for key in row[-1]}
    while eligible and len(selected) < limit:
        def score(candidate):
            identifier, kind, _, trace, _, features = candidate
            weight = sum(WEIGHTS[label] * (12. if seen == 0 else 1. / (1. + np.log1p(seen)))
                         for feature, (label, seen) in features.items() if feature not in used_features)
            gap = min((trace.distance(previous) for previous in used_paths), default=125.)
            return (weight + 6. / (1 + primary_classes[kind]) + min(gap, 125.) / 125., identifier)
        identifier, kind, center, trace, waypoints, nearby = max(eligible, key=score)
        index = len(selected) + 1
        poses = [wp.transform for wp in waypoints]
        primary_classes[kind] += 1
        new_features = [{'id':key, 'candidate_kind':label} for key, (label, seen) in sorted(nearby.items())
                        if key not in used_features and not seen]
        to_review = [{'id':key, 'candidate_kind':label, 'prior_training_occurrences':seen}
                     for key, (label, seen) in sorted(nearby.items()) if key not in used_features and seen]
        site = {'id':f'paint-coverage-town15-{index:02d}', 'split':'train', 'target_id':identifier,
                'target_kind':kind, 'site_xyz_m':center.tolist(), 'weather':WEATHER[(index-1) % len(WEATHER)],
                'path':[[p.location.x, p.location.y, p.location.z, p.rotation.yaw, p.rotation.pitch,
                         p.rotation.roll] for p in poses],
                'waypoint_ids':[[wp.road_id, wp.section_id, wp.lane_id, wp.s] for wp in waypoints],
                'length_m':round(trace.length, 2), 'distance_to_frozen_sites_m':round(trace.distance(held_sites), 2),
                'distance_to_all_protected_m':round(trace.distance(protected), 2),
                'new_candidate_elements':new_features, 'camera_review_candidates':to_review,
                'camera_review_required':True}
        if kind == 'find_paint_near_stop_stencil':
            site['stop_line_proposals'] = line_options(context.map, center)
        restored = project_path(context.map, site)
        task, _ = task_for(context.map, site, restored)
        site['expert_route_id'] = task['id']
        site['sparse_gnss_anchors'] = task['anchors']
        selected.append(site)
        used_features.update(nearby)
        used_paths.append(trace)
        eligible = [row for row in eligible if row[0] not in used_features and row[3].distance(trace) >= 18.]
    return selected, primary_classes, opportunities


def plan(args):
    context = RoadContext(args.map.read_text())
    catalog = json.loads(args.existing_sites.read_text())
    lock = json.loads((args.output/'heldout-lock.json').read_text())
    reviewed = json.loads(args.reviewed_stops.read_text())
    coverage = json.loads(args.coverage.read_text())
    if any(item['map_sha256'] != context.map_sha256 for item in (catalog, lock, reviewed, coverage)):
        raise ValueError('Map fingerprint differs across route and label inputs')
    training = json.loads((args.output/'training-object-counts.json').read_text())
    held_audit = json.loads(args.heldout_objects.read_text())
    held_ids = {key for row in held_audit.values() for key in row['site_objects']}
    held_ids.update(site['target_id'] for site in catalog['sites'] if site['split'] != 'train')
    protected, held_sites = freeze_protected(args, context, catalog, lock)
    candidates = list(inventory(context, training, held_ids))
    sites, primary, eligible = choose_routes(context, candidates, protected, held_sites, coverage,
                                              reviewed['marks'], args.routes)
    if not sites:
        raise ValueError('No physically mapped training approach satisfies the frozen split')
    counts = Counter(item['candidate_kind'] for site in sites for item in site['new_candidate_elements'])
    reviewed_counts = Counter(item['candidate_kind'] for site in sites for item in site['camera_review_candidates'])
    if len({item['id'] for site in sites for item in site['new_candidate_elements']}) != sum(counts.values()):
        raise ValueError('Route coverage contains repeated elements')
    atomic_json(args.output/'capture-routes.json', {
        'map_sha256':context.map_sha256, 'split_separation_m':SEPARATION_M, 'planned_minimum_m':KEEP_OUT_M,
        'capture_mode':'BehaviorAgent with original RGB, LiDAR and same-frame ego poses',
        'coverage_unit':'distinct authored candidate IDs, pending camera review', 'heldout_sites':sorted(lock['sites']),
        'eligible_candidate_count':len(eligible), 'new_candidates_by_kind':counts,
        'previously_labeled_candidates_for_camera_review':reviewed_counts, 'primary_routes_by_kind':primary,
        'minimum_distance_to_heldout_m':min(site['distance_to_frozen_sites_m'] for site in sites),
        'sites':sites})
    anchors = [{'id':signal['id'], 'kind':'opendrive_stop_control_anchor', 'world':signal['world'],
                'road_id':signal['road_id'], 'governed_lanes':signal['governed_lanes'],
                'world_segment':signal['shape'].tolist() if signal['shape'] is not None else None}
               for signal in context.signals if signal['kind'] == 'stop_line_anchor']
    atomic_json(args.output/'control-signal-anchors.json', {'map_sha256':context.map_sha256, 'anchors':anchors})
    print(json.dumps({'routes':len(sites), 'primary':primary, 'new_candidates':counts,
                      'camera_review_candidates':reviewed_counts,
                      'closest_heldout_m':min(site['distance_to_frozen_sites_m'] for site in sites)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('map', 'existing-sites', 'heldout', 'heldout-objects', 'reviewed-stops', 'coverage', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--navigation-osm', type=Path)
    parser.add_argument('--closed-loop', type=Path, nargs='+', required=True)
    parser.add_argument('--routes', type=int, default=26)
    options = parser.parse_args()
    if options.routes < 1:
        parser.error('Expected a positive route count')
    plan(options)
