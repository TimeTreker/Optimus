"""Pick geographically separated Town15 routes and export only sparse mission cues."""

import argparse
import json
import math
from pathlib import Path

from agents.navigation.global_route_planner import GlobalRoutePlanner

from campus_route import connect, horizontal, locate, route_at_spawn, route_distances, teacher_plan


def crossing_on_route(wmap, route, planner, rng_side):
    plan = teacher_plan(planner, [locate(wmap, a) for a in route['anchors']])
    arc = route_distances(plan)
    candidates = []
    for idx, (point, _) in enumerate(plan[5:-5], 5):
        if not 35 < arc[idx] < arc[-1] - 42 or point.lane_width < 2.65:
            continue
        window = [a for a, _ in plan[idx - 4:idx + 5]]
        if any(wp.is_junction for wp in window):
            continue
        yaw = point.transform.rotation.yaw
        bend = max(abs((wp.transform.rotation.yaw - yaw + 180) % 360 - 180) for wp in window)
        if bend > 11:
            continue
        candidates.append((abs(arc[idx] - min(90, arc[-1] * 0.44)), point))
    if not candidates:
        return None
    point = min(candidates, key=lambda item: item[0])[1]
    geo = wmap.transform_to_geolocation(point.transform.location)
    return {'latitude': geo.latitude, 'longitude': geo.longitude, 'altitude': geo.altitude,
            'yaw_deg': point.transform.rotation.yaw, 'lane_width_m': point.lane_width, 'side': rng_side}


def footprints(wmap, route, planner):
    plan = teacher_plan(planner, [locate(wmap, a) for a in route['anchors']])
    return [point.transform.location for point, _ in plan[::5]]


def separated(current, previous):
    if horizontal(current[0], previous[0]) < 95:
        return False
    return sum(min(horizontal(p, q) for q in previous) < 12 for p in current) / len(current) < 0.3


def straight_route(wmap, spawns, planner, occupied):
    for index in [230, *range(13, len(spawns), 17)]:
        start = spawns[index].location
        lane = wmap.get_waypoint(start)
        if lane is None or lane.is_junction:
            continue
        candidates = [lane.next(distance) for distance in (36, 78, 105)]
        if any(len(points) != 1 for points in candidates):
            continue
        knots = [start, *(points[0].transform.location for points in candidates)]
        try:
            plan = teacher_plan(planner, knots)
        except (ValueError, KeyError):
            continue
        length = route_distances(plan)[-1]
        if not 90 < length < 120 or any(wp.is_junction or turn.name != 'LANEFOLLOW' for wp, turn in plan):
            continue
        heading = lane.transform.rotation.yaw
        if any(abs((wp.transform.rotation.yaw - heading + 180) % 360 - 180) > 12 for wp, _ in plan):
            continue
        trace = [wp.transform.location for wp, _ in plan[::5]]
        if not all(separated(trace, old) and separated(old, trace) for old in occupied):
            continue
        anchors = []
        for point, name in zip(knots, ('departure', 'midpoint', 'delivery_approach', 'delivery_stop')):
            geo = wmap.transform_to_geolocation(point)
            anchors.append({'name': name, 'command': 'stop' if name == 'delivery_stop' else 'follow',
                            'latitude': geo.latitude, 'longitude': geo.longitude, 'altitude': geo.altitude})
        return {'map': 'Town15', 'id': 'town15-bev-07', 'spawn_index': index,
                'expert_route_length_m': round(length, 2), 'anchors': anchors}
    raise RuntimeError('No distinct straight evaluation route was found')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=6)
    parser.add_argument('--straight-holdout', action='store_true')
    args = parser.parse_args()
    _, world = connect()
    wmap = world.get_map()
    spawns = wmap.get_spawn_points()
    planner = GlobalRoutePlanner(wmap, 2.0)
    pilot = Path('/routes/town15-campus.json')
    occupied = [footprints(wmap, json.loads(pilot.read_text()), planner)] if pilot.exists() else []
    candidates = sorted(range(1, len(spawns), 3), key=lambda value: ((value * 241) % len(spawns)))
    args.output.mkdir(parents=True, exist_ok=True)
    chosen = [json.loads(path.read_text()) for path in sorted(args.output.glob('town15-bev-*.json'))]
    occupied.extend(footprints(wmap, route, planner) for route in chosen)
    if args.straight_holdout:
        route = straight_route(wmap, spawns, planner, occupied)
        with (args.output / 'town15-bev-07.json').open('x') as file:
            json.dump(route, file, indent=2, allow_nan=False)
            file.write('\n')
        print(f"{route['id']}: spawn {route['spawn_index']}, {route['expert_route_length_m']} m", flush=True)
        return
    if len(chosen) >= args.count:
        return
    for index in candidates:
        route = route_at_spawn(wmap, spawns, planner, index)
        if route is None:
            continue
        path = footprints(wmap, route, planner)
        if not all(separated(path, old) and separated(old, path) for old in occupied):
            continue
        crossing = crossing_on_route(wmap, route, planner, -1 if len(chosen) % 2 == 0 else 1)
        if crossing is None:
            continue
        turn = route['anchors'][1]['command']
        route['id'] = f'town15-bev-{len(chosen) + 1:02d}'
        route['crossing'] = crossing
        chosen.append(route)
        occupied.append(path)
        with (args.output / (route['id'] + '.json')).open('x') as file:
            json.dump(route, file, indent=2, allow_nan=False)
            file.write('\n')
        print(f"{route['id']}: spawn {index}, {turn}, {route['expert_route_length_m']} m", flush=True)
        if len(chosen) == args.count:
            return
    raise RuntimeError(f'Only found {len(chosen)} geographically distinct routes')


if __name__ == '__main__':
    main()
