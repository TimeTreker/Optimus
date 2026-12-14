"""Prioritize physical Town15 routes that cover unvisited driving lanes."""

import argparse
from collections import defaultdict
import hashlib
import heapq
import json
import math
from pathlib import Path

import carla
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from audit_town15_road_coverage import RoadCoverage, lane_id, recorded
from collect_semantic_sites import SEPARATION_M, WEATHER, angle, walk


def path_labels(index, path, waypoint_ids=None):
    if waypoint_ids is not None:
        points = set()
        for road,section,lane,distance in waypoint_ids:
            key = road,section,lane
            if key not in index.positions:
                continue
            samples = index.positions[key]
            low = samples.searchsorted(distance-index.resolution/2-.001)
            high = samples.searchsorted(distance+index.resolution/2+.001,side='right')
            points.update((key,i) for i in range(low,high))
        return points
    observed, _ = index.observations((point[:3],math.radians(point[3])) for point in path)
    return {(lane,hit) for lane, hits in observed.items() for hit in hits}


def propose(index, observed, protected, *, include_survey=False, lead=16, follow=23, spacing=14.,
            min_length=43., max_length=82., lanes=None, precise_approach=False, min_waypoints=None):
    exclusion = protected.buffer(SEPARATION_M+5.)
    required = min_waypoints if min_waypoints is not None else 14 if precise_approach else 24
    for lane, positions in index.positions.items():
        if lanes is not None and lane not in lanes:
            continue
        road_id, _, lane_number = lane
        previous = -math.inf
        for number, s in enumerate(positions):
            if number in observed.get(lane, ()) or s-previous<spacing:
                continue
            waypoint = index.waypoint_at_sample(lane,s)
            if waypoint is None:
                continue
            point = waypoint.transform.location
            if not include_survey and exclusion.intersects(Point(point.x,point.y)):
                continue
            previous = s
            before, after = walk(waypoint,'previous',lead), walk(waypoint,'next',follow)
            sequence = [*reversed(before),waypoint,*after]
            if len(sequence)<required or (sequence[0].is_junction and not precise_approach):
                continue
            path = [[t.location.x,t.location.y,t.location.z,t.rotation.yaw,t.rotation.pitch,t.rotation.roll]
                    for t in (segment.transform for segment in sequence)]
            if any(abs(angle(b[3]-a[3]))>(45. if precise_approach else 31.) for a,b in zip(path,path[1:])):
                continue
            curve = LineString([row[:2] for row in path])
            if not min_length <= curve.length <= max_length:
                continue
            held_out = exclusion.intersects(curve)
            if held_out and not include_survey:
                continue
            yield {'split':('survey' if held_out else 'train'),'target_kind':'road','path':path,
                   'target_road_id':road_id,'target_lane_id':lane_number,
                   'distance_to_frozen_sites_m':round(curve.distance(protected),2),
                   **({'waypoint_ids':[[*lane_id(wp),wp.s] for wp in sequence]} if include_survey else {})}


def prioritize(index, existing, captured, observed, protected, limit):
    covered = {(lane,sample) for lane, points in observed.items() for sample in points}
    candidates = [site for site in existing if site['id'] not in captured]
    for number, route in enumerate(propose(index,observed,protected),1):
        candidates.append({**route,'id':f't15-road-gap-{number:04d}','weather':WEATHER[(number-1)%len(WEATHER)]})
    heap, point_sets = [], []
    for offset, candidate in enumerate(candidates):
        points = path_labels(index,candidate['path']) - covered
        point_sets.append(points)
        if points:
            bonus = 3 if candidate['target_kind'] in ('stop_line','crosswalk') else 0
            heapq.heappush(heap,(-len(points)-bonus,offset,bonus))
    priority, additions = [], []
    while heap and len(priority)<limit:
        rank, offset, bonus = heapq.heappop(heap)
        points = point_sets[offset]-covered
        if not points:
            continue
        if -len(points)-bonus != rank:
            heapq.heappush(heap,(-len(points)-bonus,offset,bonus))
            continue
        candidate = candidates[offset]
        priority.append(candidate['id'])
        if candidate['id'].startswith('t15-road-gap-'):
            additions.append(candidate)
        covered.update(points)
    projected = defaultdict(set)
    for lane,point in covered:
        projected[lane].add(point)
    return priority, additions, projected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('map','collection','capture','plan','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--limit',type=int,default=360)
    args = parser.parse_args()
    text = args.map.read_text()
    fingerprint = hashlib.sha256(text.encode()).hexdigest()
    plan = json.loads(args.plan.read_text())
    original = json.loads((args.collection/'sites.json').read_text())
    if fingerprint != plan['map_sha256'] or fingerprint != original['map_sha256']:
        raise ValueError('Capture plan, original split and map do not match')
    index = RoadCoverage(carla.Map('Town15',text),2.)
    captured = {path.parent.name for path in (args.capture/'train').glob('*/manifest.json')}
    observed, current = recorded(args.capture/'train',fingerprint,index)
    protected = unary_union([LineString([point[:2] for point in site['path']])
                             for site in original['sites'] if site['split'] != 'train'])
    priority, additions, projected = prioritize(index,plan['sites'],captured,observed,protected,args.limit)
    summary = {key:value for key,value in index.report(projected).items() if key!='roads'}
    base = {key:value for key,value in current.items() if key!='roads'}
    planned = {'map_sha256':fingerprint,'priority':priority,'new_sites':additions,
               'observed_at_planning':base,'projected_after_priorities':summary}
    with args.output.open('x') as stream:
        json.dump(planned,stream,separators=(',',':'),allow_nan=False)
    print(json.dumps({'prioritized_routes':len(priority),'new_gap_routes':len(additions),
                      'observed':base,'projected':summary}),flush=True)


if __name__ == '__main__':
    main()
