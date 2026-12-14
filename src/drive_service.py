"""Run a complete Town15 delivery without starting a recorder or trainer."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import signal
from threading import Thread
import time
from urllib.request import Request, urlopen
from uuid import uuid4

import carla
from agents.navigation.behavior_agent import BehaviorAgent
from agents.navigation.global_route_planner import GlobalRoutePlanner

from campus_route import connect, horizontal, locate, route_distances, teacher_plan
from vehicle_common import DT, WORLD_HZ, LocalOdometry, control_fields, wait_for_road


class NavigationLink:
    def __init__(self, endpoint, mission, executor):
        self.endpoint = endpoint.rstrip('/')
        self.mission = mission
        self.executor = executor
        self.pending = None
        self.cue = None
        self.updates = Counter()
        self.errors = 0

    def request(self, path, method, payload):
        body = json.dumps({'mission_id': self.mission, **payload}, allow_nan=False).encode()
        request = Request(self.endpoint + path, data=body, method=method, headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=1) as response:
            data = json.load(response)
        if data['mission_id'] != self.mission:
            raise ValueError('Navigation replied with the wrong mission id')
        return data

    def update(self, fix):
        if self.pending is not None and self.pending.done():
            try:
                self.cue = self.pending.result()
                self.updates[self.cue['maneuver']] += 1
            except (KeyError, OSError, ValueError) as error:
                if not self.errors:
                    print(f'Navigation response failed: {error}', flush=True)
                self.errors += 1
            self.pending = None
        if fix is not None and self.pending is None and (self.cue is None or fix.frame > self.cue['frame']):
            observation = {'frame': fix.frame, 'sim_time_s': fix.timestamp,
                           'latitude': fix.latitude, 'longitude': fix.longitude}
            self.pending = self.executor.submit(self.request, '/observe', 'POST', observation)
        return self.cue


class StatusHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.path != '/status':
            self.send_error(404)
            return
        body = json.dumps(self.server.status).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class VehicleSensors:
    def __init__(self, world, ego, actors):
        self.queue = SimpleQueue()
        self.fix = None
        self.imu = None
        self.collisions = []
        self.lidar_points = 0
        blueprints = world.get_blueprint_library()
        for name, kind in (('gnss', 'other.gnss'), ('imu', 'other.imu'), ('collision', 'other.collision'),
                           ('lidar', 'lidar.ray_cast')):
            bp = blueprints.find('sensor.' + kind)
            mount = carla.Transform()
            if name == 'gnss':
                bp.set_attribute('noise_lat_stddev', '0.000006')
                bp.set_attribute('noise_lon_stddev', '0.000006')
                bp.set_attribute('noise_seed', '17')
            elif name == 'lidar':
                bp.set_attribute('channels', '16')
                bp.set_attribute('range', '40')
                bp.set_attribute('points_per_second', '32000')
                bp.set_attribute('rotation_frequency', str(WORLD_HZ))
                mount = carla.Transform(carla.Location(z=ego.bounding_box.location.z + ego.bounding_box.extent.z + 0.2))
            sensor = world.spawn_actor(bp, mount, attach_to=ego)
            actors.append(sensor)
            sensor.listen(lambda data, stream=name: self.queue.put((stream, data)))

    def drain(self):
        while True:
            try:
                stream, measurement = self.queue.get_nowait()
            except Empty:
                return
            if stream == 'collision':
                self.collisions.append({'frame': measurement.frame, 'actor': measurement.other_actor.type_id})
            elif stream == 'gnss' and (self.fix is None or measurement.frame > self.fix.frame):
                self.fix = measurement
            elif stream == 'imu' and (self.imu is None or measurement.frame > self.imu.frame):
                self.imu = measurement
            elif stream == 'lidar':
                self.lidar_points = len(measurement)


def drive(server, navigation, route):
    if route['map'] != 'Town15':
        raise ValueError('This runtime is configured for Town15')
    client, world = connect()
    wmap = world.get_map()
    original = world.get_settings()
    if original.synchronous_mode:
        raise RuntimeError('A different process already owns the simulation clock')
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.no_rendering_mode = True
    settings.tile_stream_distance = 370
    settings.actor_active_distance = 300
    settings.deterministic_collisions = True
    spectator = world.get_spectator()
    original_view = spectator.get_transform()
    spawn = wmap.get_spawn_points()[route['spawn_index']]
    global_planner = GlobalRoutePlanner(wmap, 2.0)
    plan = teacher_plan(global_planner, [locate(wmap, anchor) for anchor in route['anchors']])
    goal = plan[-1][0].transform.location
    actors = []
    ego = None
    odometry = LocalOdometry()
    max_speed = distance = 0.0
    held_for_navigation = stopped_ticks = lidar_frames = 0
    step = 0
    arrived = False
    last_progress = None
    try:
        world.apply_settings(settings)
        spectator.set_transform(carla.Transform(spawn.location + carla.Location(z=17), carla.Rotation(pitch=-80)))
        wait_for_road(world, spawn.location)
        blueprint = world.get_blueprint_library().find('vehicle.sprinter.mercedes')
        blueprint.set_attribute('role_name', 'hero')
        ego = world.spawn_actor(blueprint, spawn)
        ego.apply_control(carla.VehicleControl(brake=1.0))
        sensors = VehicleSensors(world, ego, actors)
        for _ in range(24):
            world.tick()
        expert = BehaviorAgent(ego, behavior='cautious', opt_dict={'dt': DT}, map_inst=wmap, grp_inst=global_planner)
        expert.set_global_plan(plan)
        previous = ego.get_location()
        print(f"Town15 mission {route['id']}: {len(route['anchors'])} anchors, BehaviorAgent ready", flush=True)
        for step in range(150 * WORLD_HZ):
            start = time.monotonic()
            snapshot = world.get_snapshot()
            state = snapshot.find(ego.id)
            position = state.get_transform().location
            distance += horizontal(previous, position)
            previous = position
            speed = state.get_velocity().length()
            max_speed = max(max_speed, speed * 3.6)
            remaining = horizontal(position, goal)
            sensors.drain()
            if sensors.lidar_points:
                lidar_frames += 1
            cue = navigation.update(sensors.fix if (step % 4 == 0 or navigation.cue is None) else None)
            nav_fresh = cue is not None and 0 <= snapshot.frame - cue['frame'] <= 20
            imu_valid = sensors.imu is not None and 0 <= snapshot.frame - sensors.imu.frame <= 4
            odom = odometry.update(snapshot.timestamp.elapsed_seconds, speed, sensors.imu.gyroscope.z) if imu_valid else None
            if sensors.collisions:
                action = carla.VehicleControl(brake=1.0)
                phase = 'collision_stop'
            elif not nav_fresh:
                action = carla.VehicleControl(brake=1.0)
                phase = 'waiting_for_navigation'
                held_for_navigation += 1
            else:
                cap = 8.0 if cue['maneuver'] == 'stop' else 18.0
                expert._behavior.max_speed = min(cap, max(5.0, 0.85 * remaining))
                action = expert.run_step()
                phase = 'driving'
            response = client.apply_batch_sync([carla.command.ApplyVehicleControl(ego.id, action)])[0]
            if response.error:
                raise RuntimeError(response.error)
            world.tick()
            last_progress = {'phase': phase, 'mission_id': navigation.mission, 'route': route['id'],
                             'policy': 'carla_behavior_agent', 'frame': snapshot.frame, 'elapsed_sim_s': round(step * DT, 2),
                             'speed_kmh': round(speed * 3.6, 2), 'traveled_m': round(distance, 2),
                             'goal_distance_m': round(remaining, 2), 'navigation': cue, 'odom': odom,
                             'lidar_points': sensors.lidar_points, 'control': control_fields(action)}
            server.status = last_progress
            if sensors.collisions:
                break
            if expert.done() and remaining <= 4 and speed < 0.25 and nav_fresh and cue['target_anchor'] == len(route['anchors']) - 1:
                stopped_ticks += 1
                if stopped_ticks >= 30:
                    arrived = True
                    break
            else:
                stopped_ticks = 0
            if step and step % (10 * WORLD_HZ) == 0:
                print(f'{step * DT:.0f}s sim: {distance:.1f}m traveled, {remaining:.1f}m to goal, {phase}', flush=True)
            time.sleep(max(0, 1 / 30 - (time.monotonic() - start)))
        # Drain late event messages before declaring the mission successful.
        for _ in range(4):
            world.tick()
            sensors.drain()
        report = {**last_progress, 'phase': 'complete' if arrived and not sensors.collisions else 'failed',
                  'map': wmap.name, 'server_version': client.get_server_version(), 'client_version': client.get_client_version(),
                  'planned_distance_m': round(route_distances(plan)[-1], 2), 'anchors': len(route['anchors']),
                  'max_speed_kmh': round(max_speed, 2), 'collision_events': sensors.collisions,
                  'navigation_updates': dict(navigation.updates), 'navigation_errors': navigation.errors,
                  'frames_held_for_navigation': held_for_navigation, 'frames_with_live_lidar': lidar_frames}
        server.status = report
        return report
    finally:
        for actor in reversed(actors):
            actor.stop()
            actor.destroy()
        if ego is not None:
            ego.destroy()
        spectator.set_transform(original_view)
        world.apply_settings(original)


def main():
    mission_id = uuid4().hex
    signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    with ThreadingHTTPServer(('0.0.0.0', 8080), StatusHandler) as server, ThreadPoolExecutor(max_workers=1) as executor:
        server.status = {'phase': 'initializing', 'mission_id': mission_id}
        runner = Thread(target=server.serve_forever, daemon=True)
        runner.start()
        try:
            link = NavigationLink(os.environ['NAVIGATION_URL'], mission_id, executor)
            route = link.request('/mission', 'PUT', {})['route']
            result = drive(server, link, route)
            output = Path(os.environ.get('MISSION_REPORTS', '/data/runtime'))
            output.mkdir(parents=True, exist_ok=True)
            path = output / (mission_id + '.json')
            with path.open('x') as file:
                json.dump(result, file, indent=2, allow_nan=False)
                file.write('\n')
            print(f"Mission {result['phase']}: {path}", flush=True)
            if result['phase'] != 'complete':
                raise SystemExit(1)
        finally:
            server.shutdown()
            runner.join()


if __name__ == '__main__':
    main()
