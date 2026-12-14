"""Plan new real-vehicle approaches inside Town15's training geography."""

import argparse
from collections import Counter
import json
from pathlib import Path

import carla
import numpy as np
from shapely.ops import unary_union

from collect_marking_coverage import track
from collect_semantic_sites import SEPARATION_M, WEATHER, walk
from collect_supplemental_markings import line_options
from export_road_context import RoadContext


def approaches(road, center):
    seen = set()
    for dx, dy in ((0,0), (4,0), (-4,0), (0,4), (0,-4), (7,7), (-7,-7), (-7,7), (7,-7)):
        origin = carla.Location(x=float(center[0])+dx, y=float(center[1])+dy, z=float(center[2]))
        waypoint = road.get_waypoint(origin)
        if waypoint is None:
            continue
        key = waypoint.road_id, waypoint.lane_id, round(waypoint.s / 4)
        if key in seen:
            continue
        seen.add(key)
        transform = waypoint.transform
        offset = center - [transform.location.x, transform.location.y, transform.location.z]
        yaw = np.deg2rad(transform.rotation.yaw)
        lateral = abs(offset[0] * np.sin(yaw) - offset[1] * np.cos(yaw))
        if lateral > 8. or abs(offset[2]) > 2.:
            continue
        earlier, later = walk(waypoint, 'previous', 16), walk(waypoint, 'next', 12)
        if len(earlier) < 13 or len(later) < 9:
            continue
        points = [wp.transform for wp in [*reversed(earlier), waypoint, *later]]
        path = [[p.location.x,p.location.y,p.location.z,p.rotation.yaw,p.rotation.pitch,p.rotation.roll] for p in points]
        curve = track(path)
        if 45. <= curve.length <= 62.:
            yield lateral, path, curve


def create_plan(context, original, prior_capture, labels, count):
    frozen = unary_union([track(site['path']) for site in original if site['split'] != 'train'])
    training = unary_union([track(site['path']) for site in original + prior_capture if site['split'] == 'train'])
    known = {site['target_id'] for site in prior_capture} | labels
    stop_anchors = np.stack([x['world'].mean(0) for x in context.objects if x['kind']=='stop_line'])
    options = []
    for feature in context.objects:
        name, world = feature['id'], feature['world']
        kind = ('crosswalk' if feature['kind']=='crosswalk' else
                'stop_line' if feature['source_name']=='Stencil_STOP' else None)
        if world is None or kind is None or name in known:
            continue
        center = world.mean(0)
        if kind == 'stop_line' and np.linalg.norm(stop_anchors - center, axis=1).min() < 9.:
            continue
        candidates = [(curve.distance(training), -lateral, path, curve) for lateral,path,curve
                      in approaches(context.map, center) if curve.distance(frozen) >= SEPARATION_M + 4.]
        if not candidates:
            continue
        separation, _, path, curve = max(candidates, key=lambda entry:(min(45.,entry[0]),entry[1]))
        proposals = line_options(context.map, center) if kind=='stop_line' else []
        if kind=='stop_line' and not proposals:
            continue
        options.append((kind, separation, name, center, path, curve, proposals))
    print('Eligible', dict(Counter(option[0] for option in options)), flush=True)
    result = []
    while options and len(result) < count:
        wanted = 'stop_line' if len(result) % 2 == 0 else 'crosswalk'
        kind,separation,name,center,path,curve,proposals = max(
            options, key=lambda entry:(entry[0]==wanted, min(100.,entry[1]), entry[2]))
        index = len(result) + 1
        result.append({'id':f't15-drive-r2-{index:02d}', 'split':'train', 'target_kind':kind, 'target_id':name,
                       'site_xyz_m':center.tolist(), 'path':path, 'weather':WEATHER[(index-1)%len(WEATHER)],
                       'stop_line_proposals':proposals, 'distance_to_frozen_sites_m':round(curve.distance(frozen),2)})
        options = [entry for entry in options if entry[2] != name and entry[5].distance(curve) >= 14.]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sites', type=int, default=12)
    args = parser.parse_args()
    context = RoadContext(args.map.read_text())
    old = json.loads((args.collection / 'sites.json').read_text())
    audit = json.loads((args.collection / 'marking-coverage-physical-town15-audit/audit.json').read_text())
    prior = json.loads((args.collection / 'physical-town15-marking-sites.json').read_text())
    if not (context.map_sha256==old['map_sha256']==prior['map_sha256']==audit['map_sha256']):
        raise ValueError('Town15 map provenance differs')
    labels = {mark['id'] for rows in audit['frames'].values() for row in rows for mark in row['supported']}
    sites = create_plan(context, old['sites'], prior['sites'], labels, args.sites)
    if not sites:
        raise ValueError('No new approaches are outside the frozen Town15 evaluation geography')
    with args.output.open('x') as out:
        json.dump({'map_sha256':context.map_sha256,'split_separation_m':SEPARATION_M,'sites':sites}, out, indent=2)
    print('Planned',dict(Counter(site['target_kind'] for site in sites)),flush=True)


if __name__ == '__main__':
    main()
