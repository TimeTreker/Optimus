"""Drive CARLA with a learned BEV policy on an unseen GNSS route."""

import argparse
from collections import defaultdict, deque
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import signal
import time

import carla
import numpy as np
import torch

from bev_policy import (BEV_SIZE, CAMERAS, IMAGE_SIZE, SECONDS, X_RANGE, Y_RANGE, MetisBEV, camera_pixels,
                        camera_size, lidar_grid, matches_sensor_rig, relative_pose, route_state)
from bev_preview import Preview
from bev_replay_capture import ReplayCapture
from campus_route import connect, horizontal, locate
from collect import attach, axes
from crossing_scene import PedestrianCrossing
from road_network import load_network
from sparse_nav import SparseNavigator
from vehicle_common import DT, WORLD_HZ, LocalOdometry, control_fields, steering_geometry, wait_for_road


class SensorWindow:
    def __init__(self, queue, use_camera, route, vehicle, lidar_mount, preview=None, image_size=IMAGE_SIZE):
        self.queue = queue
        self.camera = use_camera
        self.image_size = image_size
        self.required = {'gnss', 'imu', 'lidar'} | (set(CAMERAS) if use_camera else set())
        self.pending = defaultdict(dict)
        self.vehicle_by_frame = {}
        self.last_frame = -1
        self.navigator = SparseNavigator(route['anchors'], route.get('sd_route'))
        self.odom = LocalOdometry()
        self.history = deque(maxlen=12)
        self.collisions = []
        self.route = route
        self.vehicle = vehicle
        self.lidar_mount = lidar_mount
        self.raw_lidar = None
        self.matched_cloud = None
        self.matched_front = None
        self.preview = preview

    def read(self, frame):
        while True:
            try:
                name, data = self.queue.get_nowait()
            except Empty:
                break
            if name == 'collision':
                self.collisions.append({'frame': data.frame, 'actor': data.other_actor.type_id})
            elif name == 'lidar' and (self.raw_lidar is None or data.frame > self.raw_lidar.frame):
                self.raw_lidar = data
            if name != 'collision' and self.last_frame < data.frame <= frame:
                self.pending[data.frame][name] = data
        valid = [key for key, value in self.pending.items() if key in self.vehicle_by_frame and self.required <= value.keys()]
        if not self.camera and self.last_frame >= 0:
            valid = [key for key in valid if key >= self.last_frame + 2]
        if not valid:
            return None
        self.last_frame = max(valid)
        data = self.pending[self.last_frame]
        self.matched_front = data.get('front')
        if self.preview and self.camera:
            self.preview.frame('front', self.matched_front)
        gnss, imu = data['gnss'], data['imu']
        self.matched_accel = axes(imu.accelerometer)
        timestamp = self.vehicle_by_frame[self.last_frame]['timestamp']
        if any(abs(data[key].timestamp - timestamp) > 0.003 for key in self.required):
            raise RuntimeError('The live sensor bundle cannot be matched to its capture time')
        row = {'sim_time_s': timestamp, 'vehicle': self.vehicle_by_frame[self.last_frame],
               'gnss': {'latitude': gnss.latitude, 'longitude': gnss.longitude},
               'imu': {'gyro_radps': axes(imu.gyroscope), 'compass_rad': imu.compass},
               'navigation': self.navigator.update(gnss.latitude, gnss.longitude),
               'odom': self.odom.update(timestamp, self.vehicle_by_frame[self.last_frame]['speed_mps'], imu.gyroscope.z)}
        rgb = (np.stack([camera_pixels(data[name], self.image_size) for name in CAMERAS])
               if self.camera else np.zeros(1, dtype=np.uint8))
        cloud = np.frombuffer(data['lidar'].raw_data, dtype=np.float32).reshape(-1, 4)
        self.matched_cloud = cloud
        grid = lidar_grid(cloud, self.lidar_mount)
        previous = next((item for item in reversed(self.history) if item[0]['sim_time_s'] <= timestamp - 0.32), None)
        if previous is None:
            previous = self.history[0] if self.history else (row, rgb, grid)
        self.history.append((row, rgb, grid))
        self.pending = defaultdict(dict, {key: val for key, val in self.pending.items() if key > self.last_frame})
        self.vehicle_by_frame = {key: val for key, val in self.vehicle_by_frame.items() if key >= self.last_frame}
        inputs = (np.stack((previous[1], rgb)), np.stack((previous[2], grid)), relative_pose(previous[0], row),
                  route_state(row, self.route, self.vehicle))
        return row, tuple(torch.from_numpy(value[None]) for value in inputs)

    def obstacle(self, frame, speed):
        if self.raw_lidar is None or frame - self.raw_lidar.frame > 8:
            return True
        cloud = np.frombuffer(self.raw_lidar.raw_data, dtype=np.float32).reshape(-1, 4)
        x, y, z = (cloud[:, :3] + np.asarray(self.lidar_mount['xyz_m'])).T
        ahead = 3.6 + 0.55 * speed + speed * speed / 5.8
        in_path = (x > 2.85) & (x < ahead) & (abs(y) < 1.13) & (z > 0.42) & (z < 2.35)
        return int(in_path.sum()) >= 4


def follow_prediction(path, action, row, last_steer, vehicle):
    speed = row['vehicle']['speed_mps']
    nav = row['navigation']
    lookahead = max(2.8, 1.1 * speed)
    forward = [point for point in path if point[0] > 0.65]
    point = next((point for point in forward if np.linalg.norm(point[:2]) >= lookahead), forward[-1] if forward else None)
    pursuit = 0.0
    if point is not None:
        x, y = point[:2]
        curvature = 2 * y / max(x * x + y * y, 3)
        pursuit = math.atan(vehicle['wheelbase_m'] * curvature) / math.radians(vehicle['max_front_steer_deg'])
    steer = float(np.clip(0.38 * last_steer + 0.62 * (0.20 * action[0] + 0.80 * pursuit), -0.48, 0.48))
    target_speed = float(np.clip(path[:2, 2].mean(), 0, 4.2))
    if nav['maneuver'] == 'stop':
        if nav['target_distance_m'] <= 2.5:
            return carla.VehicleControl(steer=steer, brake=1.0)
        target_speed = min(target_speed, 0.72 * nav['target_distance_m'])
    speed_error = target_speed - speed
    # Track the planner's speed profile. The imitated instantaneous brake action is auxiliary.
    # Using it as a second longitudinal controller can contradict a moving trajectory.
    if target_speed < 0.35 or not forward:
        return carla.VehicleControl(steer=steer, brake=0.65)
    brake = float(np.clip(-0.52 * speed_error, 0, 0.8)) if speed_error < -0.16 else 0.0
    throttle = float(np.clip(0.3 * speed_error + 0.10 * action[1], 0, 0.48)) if not brake else 0.0
    if not brake and speed < 0.45 and speed_error > 0.45:
        # The Sprinter needs extra launch torque; the command still requires a positive predicted speed.
        throttle = max(throttle, 0.48)
    return carla.VehicleControl(steer=steer, throttle=throttle, brake=brake)


def test(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    device = torch.device(getattr(args,'device','cpu'))
    route = json.loads(args.route.read_text())
    native = getattr(args, 'acs12', False)
    laser_only = getattr(args,'native_lidar_only',False)
    if laser_only and not native:
        raise ValueError('Native Town15 diagnostic only')
    if native and (args.preview or not args.replay or route['map'] != 'Town15'):
        raise ValueError('Native driving requires a Town15 simulator replay')
    if not native and (route['id'] in checkpoint['trained_routes'] or route['id'] in checkpoint['validation_routes']):
        raise ValueError('Closed-loop target must be separate from training and validation')
    navigation = None
    if args.navigation_osm:
        route, nodes = load_network(args.navigation_osm).plan(route)
        navigation = {'file': args.navigation_osm.name, 'routed_nodes': len(nodes)}
        print(f"OSM navigation: {route['id']} routed over {len(nodes)} nodes", flush=True)
    if native:
        from metis_town15_live import NativeDrive
        from acs_v153 import ARCH
        from route_acs_v153 import road_packet
        local = checkpoint['arch'] == ARCH
        if local and not route.get('sd_route'):
            raise ValueError('V1.53 requires road-level routing')
        model = NativeDrive(checkpoint, device, None if local else route, laser_only=laser_only)
        use_camera, topology = not laser_only, None
        checkpoint = {'epoch': model.epoch}
    else:
        use_camera = checkpoint['use_camera']
        topology = checkpoint.get('topology')
        model = MetisBEV(checkpoint['calibration'], use_camera, structured=checkpoint.get('structured', False),
                            topology=topology is not None, image_encoder=checkpoint.get('image_encoder'),
                            camera_lift=checkpoint.get('camera_lift'), temporal_fusion=checkpoint.get('temporal_fusion'),
                            calibration_hint=checkpoint.get('calibration_hint',False),
                            high_res_detail=checkpoint.get('high_res_detail',False),
                            scene_conditioned_speed=checkpoint.get('scene_conditioned_speed', False))
        model.load_state_dict(checkpoint['state_dict'])
        model.to(device).eval()
    lane_head = None
    element_head = None
    if 'directed_lane_graph' in checkpoint:
        from lane_graph import DirectedLaneHead

        lane_head = DirectedLaneHead.from_checkpoint(checkpoint['directed_lane_graph']).to(device).eval()
    traffic = checkpoint.get('traffic_vectors', {})
    if traffic.get('detail_source') == 'learned_camera_lift' and len(traffic.get('heads', ())) == 1:
        from traffic_vectors import TrafficVectorHead

        element_head = TrafficVectorHead.from_checkpoint(traffic['heads'][0]).to(device).eval()
        kinds = getattr(args, 'perception_classes', None) or traffic['heads'][0].get('supervised_classes', element_head.shapes)
        if not set(kinds) <= element_head.shapes.keys():
            raise ValueError('The requested perception classes are missing from the model head')
        element_thresholds = {kind: traffic['thresholds'].get(kind, .90) for kind in kinds}
    elif getattr(args, 'perception_classes', None):
        raise ValueError('The checkpoint does not supply a compatible perception head')
    client, world = connect()
    wmap = world.get_map()
    if native and wmap.name.rsplit('/', 1)[-1] != 'Town15':
        raise RuntimeError('Expected Town15')
    original = world.get_settings()
    if original.synchronous_mode:
        raise RuntimeError('Another process owns the simulator clock')
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.no_rendering_mode = not use_camera
    settings.tile_stream_distance = 370
    settings.actor_active_distance = 300
    settings.deterministic_collisions = True
    spectator = world.get_spectator()
    view, weather = spectator.get_transform(), world.get_weather()
    start = wmap.get_spawn_points()[route['spawn_index']]
    goal = locate(wmap, route['anchors'][-1])
    queue, actors = SimpleQueue(), []
    ego = crossing = None
    status = 'timeout'
    total = 0.0
    stopped = offroad = guard_ticks = stale_ticks = learned_ticks = 0
    learned_yield_ticks = guarded_yield_ticks = 0
    model_updates, timings, trace = 0, [], []
    exact_poses, graph_trace = {}, []
    perception_trace = []
    last_motion_time = 0.0
    start_frame = 0
    predicted = None
    plan_obs = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    preview = Preview(args.output.parent) if args.preview else None
    replay = ReplayCapture(args.output.parent) if getattr(args, 'replay', False) and use_camera else None
    last_source = 'initial_brake'
    crossing_phase = None
    try:
        if preview:
            preview.status(phase='loading', sim_s=0, speed_kmh=0, traveled_m=0)
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        spectator.set_transform(carla.Transform(start.location + carla.Location(z=17), carla.Rotation(pitch=-80)))
        wait_for_road(world, start.location)
        bp = world.get_blueprint_library().find('vehicle.sprinter.mercedes')
        bp.set_attribute('role_name', 'hero')
        ego = world.spawn_actor(bp, start)
        ego.apply_control(carla.VehicleControl(brake=1.0))
        calibration = attach(world, ego, queue, actors, lidar_only=not use_camera)
        if not native and not matches_sensor_rig(calibration, checkpoint):
            raise RuntimeError('Live sensor rig differs from the trained policy geometry')
        camera_calibration = model.camera_parameters(calibration)
        wheelbase, max_steer = steering_geometry(ego.get_physics_control())
        if wheelbase is None or max_steer <= 0.:
            raise RuntimeError('The vehicle has invalid steering geometry')
        vehicle = {'wheelbase_m': wheelbase, 'max_front_steer_deg': max_steer,
                   'dimensions_m': [2 * x for x in axes(ego.bounding_box.extent)]}
        sensors = SensorWindow(queue, use_camera, route, vehicle, calibration['lidar']['mount'], preview,
                               (480, 270) if native else camera_size(checkpoint))
        if navigation is not None:
            navigation['turns'] = [{'start_m': start, 'end_m': end, 'maneuver': maneuver}
                                   for start, end, maneuver in sensors.navigator.sd.turns]
            if replay or laser_only:
                altitude = route['anchors'][0]['altitude']
                navigation['guidance_xy_m'] = [axes(locate(wmap, {'latitude': lat, 'longitude': lon,
                                                                 'altitude': altitude}))[:2]
                                               for lat, lon in route['sd_route']['points']]
                navigation['goal_xy_m'] = axes(goal)[:2]
        if (preview or replay) and use_camera:
            camera_bp = world.get_blueprint_library().find('sensor.camera.rgb')
            for key, value in {'image_size_x': '960' if preview else '640', 'image_size_y': '540' if preview else '360',
                               'fov': '84', 'sensor_tick': '0.05',
                               'enable_postprocess_effects': 'true', 'post_process_profile': 'Cinematic',
                               'enable_dlss': 'false', 'use_ray_tracing': 'false'}.items():
                if camera_bp.has_attribute(key):
                    camera_bp.set_attribute(key, value)
            chase = world.spawn_actor(camera_bp, carla.Transform(carla.Location(x=-9.1, z=4.8),
                                      carla.Rotation(pitch=-14)), attach_to=ego,
                                      attachment_type=carla.AttachmentType.Rigid)
            actors.append(chase)
            def publish_chase(image):
                if preview:
                    preview.frame('chase', image)
                if replay:
                    replay.chase(image)

            chase.listen(publish_chase)
        for _ in range(25):
            world.tick()
        if args.crossing:
            crossing = PedestrianCrossing(world, wmap, route['crossing'])
        initial_speed = getattr(args, 'initial_speed', 0.)
        if initial_speed:
            if not native or initial_speed != 3.:
                raise ValueError('Only the separate Town15 rolling-start experiment may set initial speed')
            # A one-time initial condition in simulation. All subsequent
            # accelerations and steering are controlled by the normal loop.
            ego.apply_control(carla.VehicleControl())
            direction = ego.get_transform().get_forward_vector()
            ego.set_target_velocity(carla.Vector3D(x=initial_speed * direction.x, y=initial_speed * direction.y,
                                                  z=initial_speed * direction.z))
            world.tick()
        current_control = carla.VehicleControl(brake=1.0)
        previous_position = ego.get_location()
        last_row = None
        wheel = carla.VehicleWheelLocation
        print(f"Driving route {route['id']} with checkpoint epoch {checkpoint['epoch']}, camera={use_camera}", flush=True)
        for step in range(round(args.seconds * WORLD_HZ)):
            tick_start = time.monotonic()
            snapshot = world.get_snapshot()
            frame, sim_time = snapshot.frame, step * DT
            if step == 0:
                start_frame = frame
            state = snapshot.find(ego.id)
            transform = state.get_transform()
            position, speed = transform.location, state.get_velocity().length()
            total += horizontal(previous_position, position)
            previous_position = position
            if speed > 0.45:
                last_motion_time = sim_time
            sensors.vehicle_by_frame[frame] = {'timestamp': snapshot.timestamp.elapsed_seconds, 'speed_mps': speed,
                                               'steer_left_deg': ego.get_wheel_steer_angle(wheel.FL_Wheel),
                                               'steer_right_deg': ego.get_wheel_steer_angle(wheel.FR_Wheel)}
            if lane_head is not None:
                exact_poses[frame] = {'xyz_m': axes(position), 'yaw_rad': math.radians(transform.rotation.yaw)}
                exact_poses.pop(frame - 32,None)
            reading = sensors.read(frame)
            if replay and reading is not None:
                replay.record(sensors.matched_front)
            controller_source = 'learned'
            if reading is not None:
                last_row, inputs = reading
                start_infer = time.perf_counter()
                sample_due = model_updates % 5 == 0
                sample_lanes = sample_due and lane_head is not None and sensors.last_frame in exact_poses
                sample_perception = sample_due and element_head is not None
                sample_detail = sample_perception or (sample_lanes and lane_head.detail_features is not None)
                with torch.inference_mode():
                    if native:
                        road = (road_packet(sensors.navigator.sd, last_row, route['anchors'][-1]['command']=='stop')
                                if local else None)
                        measured = ({k:last_row[k] for k in ('sim_time_s','imu','vehicle')} if local else last_row)
                        outputs = model.step(sensors.last_frame, measured, sensors.matched_accel,
                                             None if laser_only else inputs[0][0, -1], sensors.matched_cloud, road)
                        element_prediction = lane_prediction = None
                    else:
                        rgb,lidar,motion,drive_state = [value.to(device) for value in inputs]
                        features = model.encode_bev(rgb,lidar,motion,camera_calibration=camera_calibration,
                                                    use_odometry_prior=checkpoint.get('use_odometry_prior',False),
                                                    return_detail=sample_detail)
                        shared,detail = features if sample_detail else (features,None)
                        element_prediction = element_head(detail, shared) if sample_perception else None
                        outputs = model.decode_drive(shared,lidar,drive_state,diagnostics=preview is not None)
                        lane_prediction = lane_head(shared, detail) if sample_lanes else None
                    if device.type == 'cuda':
                        torch.cuda.synchronize(device)
                    outputs = tuple(value.cpu() if value is not None else None for value in outputs)
                elapsed_ms = (time.perf_counter() - start_infer) * 1000
                timings.append(elapsed_ms)
                if element_prediction is not None:
                    elements = element_head.decode(element_prediction, element_thresholds)[0]
                    perception_trace.append({'frame': sensors.last_frame, 'sim_time_s': last_row['sim_time_s'],
                                             'road_elements': elements})
                if lane_prediction is not None:
                    sample = {'frame':sensors.last_frame,'pose':exact_poses[sensors.last_frame],
                              'graph':lane_head.decode(lane_prediction)}
                    if element_prediction is not None:
                        sample['road_elements'] = elements
                    graph_trace.append(sample)
                action, path = outputs[:2]
                current_control = follow_prediction(path[0].numpy(), action[0].numpy(), last_row, current_control.steer, vehicle)
                predicted = {'action': action[0].tolist(), 'path': path[0].tolist()}
                if native:
                    predicted['native'] = model.debug
                if preview:
                    plan_obs = {'inference_ms': elapsed_ms, 'observation_frame': sensors.last_frame,
                                'lidar': inputs[1][0, 1, 1:4].amax(0).numpy(),
                                'topology_probability': outputs[2][0].numpy() if topology else None,
                                'topology_config': topology,
                                'local_cloud': sensors.matched_cloud, 'lidar_xyz_m': sensors.lidar_mount['xyz_m'],
                                'navigation': {**last_row['navigation'], **last_row['gnss'], 'route_id': route['id'],
                                               'heading_rad': last_row['imu']['compass_rad']}}
                model_updates += 1
            if last_row is None or frame - sensors.last_frame > 8:
                applied = carla.VehicleControl(brake=1.0)
                controller_source = 'stale_sensor_stop'
                stale_ticks += 1
            elif sensors.obstacle(frame, speed):
                applied = carla.VehicleControl(steer=current_control.steer, brake=1.0)
                controller_source = 'lidar_guard'
                guard_ticks += 1
            else:
                applied = current_control
                learned_ticks += 1
            if crossing:
                crossing_phase = crossing.update(snapshot, position, speed)
                crossing.record_action(applied.brake)
                if crossing_phase == 'crossing' and applied.brake >= 0.2:
                    learned_yield_ticks += controller_source == 'learned'
                    guarded_yield_ticks += controller_source == 'lidar_guard'
            if sensors.collisions:
                status = 'collision'
                break
            remaining = horizontal(position, goal)
            if preview and step % 3 == 0:
                nav = last_row['navigation'] if last_row else None
                preview.status(phase='driving' if model_updates else 'loading', sim_s=sim_time,
                               speed_kmh=speed * 3.6, traveled_m=total, goal_distance_m=remaining,
                               model_updates=model_updates, control_source=controller_source,
                               maneuver=nav['maneuver'] if nav else None)
            on_road = wmap.get_waypoint(position, project_to_road=False, lane_type=carla.LaneType.Driving) is not None
            offroad = offroad + 1 if not on_road and total > 3 else 0
            if offroad > 12:
                status = 'left_drivable_lane'
                break
            if remaining < 5 and speed < 0.25 and last_row is not None and last_row['navigation']['target_anchor'] == len(route['anchors']) - 1:
                stopped += 1
                if stopped >= 25:
                    status = 'complete'
                    break
            else:
                stopped = 0
            if sim_time - last_motion_time > 14 and remaining >= 5:
                status = 'stalled'
                break
            if getattr(args,'control_ticks',False) or step % 2 == 0:
                pose = state.get_transform()
                trace.append({'frame': frame, 'sim_time_s': sim_time, 'speed_mps': speed, 'traveled_m': total,
                              'ego_pose': {'xyz_m': axes(pose.location), 'yaw_deg': pose.rotation.yaw},
                              'goal_distance_m': remaining, 'command': last_row['navigation'] if last_row else None,
                              'source': controller_source, 'sensor_frame': sensors.last_frame, 'control': control_fields(applied),
                              'prediction': predicted, 'crossing_phase': crossing_phase})
                if getattr(args,'control_ticks',False):
                    # Observe existing decisions only. Some control ticks reuse a prediction.
                    trace[-1].update(applied_tick=True, fresh=reading is not None, update=model_updates,
                        measured_speed=last_row['vehicle']['speed_mps'] if last_row else None,
                        requested=control_fields(current_control),
                        wheel_deg=[sensors.vehicle_by_frame[frame][key] for key in
                                   ('steer_left_deg','steer_right_deg')])
            result = client.apply_batch_sync([carla.command.ApplyVehicleControl(ego.id, applied)])[0]
            if result.error:
                raise RuntimeError(result.error)
            last_source = controller_source
            if preview and reading is not None:
                preview.diagnostics(**plan_obs, frame=frame, sim_s=sim_time, speed_mps=speed, traveled_m=total,
                                    control_source=controller_source, applied=control_fields(applied),
                                    plan=predicted['path'], auxiliary=predicted['action'], horizon_s=SECONDS,
                                    observation_age_ms=(frame - sensors.last_frame) * DT * 1000,
                                    bev={'size': BEV_SIZE, 'x_m': X_RANGE, 'y_m': Y_RANGE,
                                         'vehicle_dimensions_m': vehicle['dimensions_m'][:2]})
            world.tick()
            if step and step % 200 == 0:
                print(f'{sim_time:.0f}s sim: {total:.1f} m traveled, {remaining:.1f} m from goal, {controller_source}', flush=True)
            time.sleep(max(0, 1 / 24 - (time.monotonic() - tick_start)))
        if replay:
            replay.record(sensors.matched_front, force=True)
            terminal = {'frame': frame, 'sim_time_s': sim_time, 'speed_mps': speed, 'traveled_m': total,
                        'ego_pose': {'xyz_m': axes(position), 'yaw_deg': transform.rotation.yaw},
                        'goal_distance_m': horizontal(position, goal), 'command': last_row['navigation'] if last_row else None,
                        'source': last_source, 'sensor_frame': sensors.last_frame, 'control': control_fields(ego.get_control()),
                        'prediction': predicted, 'crossing_phase': crossing_phase}
            if getattr(args,'control_ticks',False):
                terminal.update(applied_tick=False, fresh=False, update=model_updates)
            if trace and trace[-1]['frame'] == frame:
                trace[-1] = terminal
            else:
                trace.append(terminal)
        response = client.apply_batch_sync([carla.command.ApplyVehicleControl(ego.id, carla.VehicleControl(brake=1.0))])[0]
        if response.error:
            raise RuntimeError(response.error)
        for _ in range(4):
            settle_frame = world.tick()
            sensors.read(settle_frame)
        if sensors.collisions:
            status = 'collision'
        remaining = horizontal(state.get_transform().location, goal)
        report = {'result': status, 'map': wmap.name, 'route': route['id'], 'seen_in_training': None if native else False,
                  'policy': model.policy if native else 'MetisBEV', 'expert_used': False, 'camera': use_camera, 'checkpoint_epoch': checkpoint['epoch'],
                  'decoder_overfit_epoch': checkpoint.get('decoder_overfit_epoch'),
                  'scene_conditioned_speed': checkpoint.get('scene_conditioned_speed', False), 'start_frame': start_frame,
                  'navigation_map': navigation,
                  'topology_head': topology,
                  'directed_lane_graph_samples':len(graph_trace),
                  'road_element_samples':len(perception_trace),
                  'road_element_thresholds':element_thresholds if element_head is not None else None,
                  'structured_decoder': checkpoint.get('structured', False),
                  'controller': 'trajectory steering and speed tracking with separate LiDAR braking guard',
                  'vehicle_steering': {'wheelbase_m': wheelbase, 'max_front_steer_deg': max_steer},
                  'planned_route_length_m': route['expert_route_length_m'], 'traveled_m': total, 'goal_distance_m': remaining,
                  'speed_mps': speed, 'sim_frames': frame - start_frame, 'model_updates': model_updates,
                  'model_control_ticks': learned_ticks, 'lidar_guard_ticks': guard_ticks, 'stale_sensor_ticks': stale_ticks,
                  'inference_p95_ms': float(np.percentile(timings, 95)) if timings else None, 'collisions': sensors.collisions,
                  'scene': {**crossing.result(), 'learned_braking_ticks': learned_yield_ticks,
                            'guard_braking_ticks': guarded_yield_ticks} if crossing else {'type': 'normal'}}
        if native:
            report['sensor_mode'] = 'lidar_diagnostic' if laser_only else 'four_cameras_lidar'
            report['initial_speed_request_mps'] = initial_speed
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        args.output.with_suffix('.jsonl').write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in trace))
        if lane_head is not None:
            with args.output.with_suffix('.graph.jsonl').open('x') as output:
                for row in graph_trace:
                    output.write(json.dumps(row,allow_nan=False)+'\n')
        if element_head is not None:
            with args.output.with_suffix('.perception.jsonl').open('x') as output:
                for row in perception_trace:
                    output.write(json.dumps(row, allow_nan=False) + '\n')
        print(json.dumps(report, indent=2), flush=True)
        if not model_updates or not learned_ticks or total < 1:
            raise RuntimeError('The closed loop did not actually move under learned control')
    finally:
        for sensor in reversed(actors):
            sensor.stop()
            sensor.destroy()
        if crossing:
            crossing.walker.destroy()
        if ego is not None:
            ego.destroy()
        spectator.set_transform(view)
        world.set_weather(weather)
        world.apply_settings(original)
        if preview:
            preview.close()
        if replay:
            replay.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial-speed', type=float, choices=[0., 3.], default=0.)
    parser.add_argument('--native-lidar-only', action='store_true', help='Missing-camera diagnostic in CARLA')
    parser.add_argument('--acs12', action='store_true', help='Use the native ACS-BEV V1.2/V1.53 simulator adapter')
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--route', required=True, type=Path)
    parser.add_argument('--navigation-osm', type=Path, help='Route over a directed road-level OSM graph')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seconds', type=float, default=135)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    parser.add_argument('--control-ticks',action='store_true',help='Record every 50 ms command and distinguish held plans')
    parser.add_argument('--crossing', action='store_true')
    parser.add_argument('--preview', action='store_true', help='Write the latest live views beside the run report')
    parser.add_argument('--replay', action='store_true', help='Record camera views synchronized with the closed-loop trace')
    parser.add_argument('--perception-classes', nargs='+', help='Restrict perception output to these supervised classes')
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error('The time limit must be positive')
    if args.output.exists() or any(args.output.with_suffix(ext).exists()
                                  for ext in ('.jsonl', '.graph.jsonl', '.perception.jsonl')):
        parser.error('Output already exists')
    signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    test(args)
