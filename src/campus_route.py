"""Create and load a small route file containing only GNSS mission anchors."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import carla
from agents.navigation.global_route_planner import GlobalRoutePlanner
from networkx import NetworkXException


def connect(host=None, port=None):
    host = os.environ.get('CARLA_HOST', 'carla') if host is None else host
    port = int(os.environ.get('CARLA_PORT', '2000')) if port is None else port
    deadline = time.monotonic() + 120
    while True:
        client = carla.Client(host, port)
        client.set_timeout(5.0)
        try:
            version = client.get_server_version()
            break
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(2)
    if version != '1.0' or client.get_client_version() != version:
        raise RuntimeError(f'Expected CARLA 1.0 on both ends, got {version}, {client.get_client_version()}')
    client.set_timeout(120.0)
    world = client.get_world()
    if world.get_map().name.rsplit('/', 1)[-1] != 'Town15':
        world = client.load_world('Town15')
    if world.get_map().name.rsplit('/', 1)[-1] != 'Town15':
        raise RuntimeError('Town15 did not load')
    return client, world


def horizontal(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def locate(wmap, anchor):
    return wmap.geolocation_to_transform(carla.GeoLocation(anchor['latitude'], anchor['longitude'], anchor['altitude']))


def teacher_plan(planner, points):
    result = []
    for a, b in zip(points, points[1:]):
        piece = planner.trace_route(a, b)
        if len(piece) < 2 or horizontal(piece[-1][0].transform.location, b) > 5:
            raise ValueError('The built-in expert could not join two GNSS anchors')
        if result and result[-1][0].id == piece[0][0].id:
            piece = piece[1:]
        result.extend(piece)
    return result


def route_distances(plan):
    arc = [0.0]
    for previous, current in zip(plan, plan[1:]):
        arc.append(arc[-1] + horizontal(previous[0].transform.location, current[0].transform.location))
    return arc


def turn_groups(plan):
    groups = []
    for index, (_, step) in enumerate(plan):
        if step.name in ('LEFT', 'RIGHT') and (index == 0 or step != plan[index - 1][1]):
            groups.append(index)
    return groups


def route_at_spawn(wmap, spawns, planner, spawn_index):
    start = spawns[spawn_index].location
    options = []
    endpoints = sorted(
        (p.location for p in spawns if 110 <= horizontal(start, p.location) <= 250),
        key=lambda p: abs(horizontal(start, p) - 175),
    )
    for target in endpoints[:160]:
        try:
            plan = teacher_plan(planner, [start, target])
        except (ValueError, KeyError, NetworkXException):
            continue
        arc = route_distances(plan)
        if not 165 <= arc[-1] <= 270 or any(step.name.startswith('CHANGELANE') for _, step in plan):
            continue
        # Anchor shortly after a turn so the learner sees the command before the junction.
        turns = turn_groups(plan)
        if len(turns) != 1 or not 24 < arc[turns[0]] < arc[-1] - 65:
            continue
        first = turns[0]
        exit_index = next((i for i in range(first + 1, len(plan)) if arc[i] > arc[first] + 10 and not plan[i][0].is_junction), None)
        if exit_index is None or arc[exit_index] > arc[-1] - 55:
            continue
        approach = min(range(exit_index + 1, len(plan)), key=lambda i: abs(arc[i] - (arc[-1] - 28)))
        end = plan[-1][0].transform.location
        if plan[-1][0].is_junction or plan[approach][0].is_junction:
            continue
        knots = [start, plan[exit_index][0].transform.location, plan[approach][0].transform.location, end]
        if horizontal(knots[-2], end) < 18:
            continue
        try:
            rebuilt = teacher_plan(planner, knots)
        except (ValueError, KeyError, NetworkXException):
            continue
        length = route_distances(rebuilt)[-1]
        if abs(arc[-1] - length) > 14 or len(turn_groups(rebuilt)) != 1:
            continue
        options.append((abs(length - 205), length, knots, plan[first][1].name.lower()))
    if not options:
        return None
    _, length, knots, turn = min(options, key=lambda option: option[0])
    labels = [('departure', 'follow'), ('junction_exit', turn), ('delivery_approach', 'follow'), ('delivery_stop', 'stop')]
    anchors = []
    for point, (name, command) in zip(knots, labels):
        geo = wmap.transform_to_geolocation(point)
        anchors.append({'name': name, 'command': command, 'latitude': geo.latitude,
                        'longitude': geo.longitude, 'altitude': geo.altitude})
    return {'map': 'Town15', 'id': 'campus-pilot-v1', 'spawn_index': spawn_index,
            'expert_route_length_m': round(length, 2), 'anchors': anchors}


def make_route(world, spawn_index):
    wmap = world.get_map()
    spawns = wmap.get_spawn_points()
    planner = GlobalRoutePlanner(wmap, 2.0)
    candidates = [spawn_index] if spawn_index is not None else [230, *range(30, len(spawns), 37)]
    for index in candidates:
        route = route_at_spawn(wmap, spawns, planner, index)
        if route is not None:
            return route
    raise RuntimeError('No campus route suitable for the pilot at the selected spawn points')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spawn', type=int, help='Restrict route search to a particular spawn index')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    _, world = connect()
    route = make_route(world, args.spawn)
    with args.output.open('x') as file:
        json.dump(route, file, indent=2)
        file.write('\n')
    print(json.dumps(route, indent=2))


if __name__ == '__main__':
    main()
