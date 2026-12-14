"""Collect one Town15 expert episode as synchronized behavior-cloning data."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import signal
import tempfile
import time

import carla
import numpy as np
from PIL import Image
from agents.navigation.behavior_agent import BehaviorAgent
from agents.navigation.global_route_planner import GlobalRoutePlanner

from campus_route import connect, horizontal, locate, route_distances, teacher_plan
from crossing_scene import PedestrianCrossing
from sparse_nav import SparseNavigator
from vehicle_common import DT, WORLD_HZ, LocalOdometry, control_fields, road_surface_height, steering_geometry, wait_for_road


SAMPLE_HZ = 10
CAMERAS = ('front', 'left', 'right', 'rear')
FUTURE_SECONDS = (0.5, 1.0, 2.0, 3.0, 4.0)


def axes(vec):
    return [vec.x, vec.y, vec.z]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def camera_rig(ego):
    box = ego.bounding_box
    roof_z = box.location.z + box.extent.z + 0.12
    mount_x = box.extent.x * 0.75
    mount_y = box.extent.y * 0.82
    for name, dx, dy, yaw in (('front', mount_x, 0, 0), ('left', 0, -mount_y, -90),
                              ('right', 0, mount_y, 90), ('rear', -mount_x, 0, 180)):
        yield name, 'sensor.camera.rgb', (box.location.x + dx, dy, roof_z, yaw, -5), {
            'sensor_tick': str(1 / SAMPLE_HZ), 'image_size_x': '480', 'image_size_y': '270',
            'fov': '105', 'enable_postprocess_effects': 'true', 'post_process_profile': 'Cinematic',
            'enable_dlss': 'false', 'use_ray_tracing': 'false',
        }
    yield 'lidar', 'sensor.lidar.ray_cast', (box.location.x, 0, roof_z + 0.22, 0, 0), {
        'sensor_tick': '0', 'channels': '32', 'range': '55', 'upper_fov': '12', 'lower_fov': '-28',
        'rotation_frequency': str(WORLD_HZ), 'points_per_second': '160000',
    }
    yield 'gnss', 'sensor.other.gnss', (0, 0, 0, 0, 0), {
        'sensor_tick': '0', 'noise_lat_stddev': '0.000006', 'noise_lon_stddev': '0.000006',
        'noise_alt_stddev': '0.15', 'noise_seed': '17',
    }
    yield 'imu', 'sensor.other.imu', (0, 0, 0, 0, 0), {'sensor_tick': '0'}
    yield 'collision', 'sensor.other.collision', (0, 0, 0, 0, 0), {}


def attach(world, ego, queue, actors, lidar_only=False):
    blueprints = world.get_blueprint_library()
    calibration = {}
    for name, kind, mount, attributes in camera_rig(ego):
        if lidar_only and name in CAMERAS:
            continue
        blueprint = blueprints.find(kind)
        applied = {}
        for key, value in attributes.items():
            if not blueprint.has_attribute(key) and key in ('use_ray_tracing', 'enable_dlss', 'post_process_profile'):
                continue
            blueprint.set_attribute(key, value)
            applied[key] = value
        x, y, z, yaw, pitch = mount
        transform = carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw, pitch=pitch))
        sensor = world.spawn_actor(blueprint, transform, attach_to=ego, attachment_type=carla.AttachmentType.Rigid)
        actors.append(sensor)
        sensor.listen(lambda data, sensor_name=name: queue.put((sensor_name, data)))
        calibration[name] = {'blueprint': kind, 'mount': {'xyz_m': [x, y, z], 'yaw_deg': yaw, 'pitch_deg': pitch},
                             'attributes': applied}
    return calibration


class Recorder:
    required = set(CAMERAS) | {'lidar', 'gnss', 'imu'}

    def __init__(self, output, anchors, queue, lidar_only=False):
        self.output = output
        self.queue = queue
        self.navigator = SparseNavigator(anchors) if anchors is not None else None
        self.odom = LocalOdometry()
        self.pending = defaultdict(dict)
        self.states = {}
        self.poses = {}
        self.attitudes = {}
        self.rows = []
        self.collisions = []
        self.first_frame = None
        self.last_frame = None
        self.expired_partial = {}
        self.cameras = () if lidar_only else CAMERAS
        self.required = set(self.cameras) | {'lidar', 'gnss', 'imu'}
        for sensor in (*self.cameras, 'lidar'):
            (output / sensor).mkdir()

    def mark(self, snapshot, ego, action, scene_phase):
        frame, timestamp = snapshot.frame, snapshot.timestamp.elapsed_seconds
        if self.first_frame is None:
            self.first_frame = frame
        self.last_frame = frame
        state = snapshot.find(ego.id)
        pose = state.get_transform()
        self.poses[frame] = (*axes(pose.location), math.radians(pose.rotation.yaw))
        self.attitudes[frame] = (pose.rotation.pitch, pose.rotation.roll)
        applied = ego.get_control()
        wheel = carla.VehicleWheelLocation
        self.states[frame] = {
            'timestamp_s': timestamp, 'speed_mps': state.get_velocity().length(),
            'steer_left_deg': ego.get_wheel_steer_angle(wheel.FL_Wheel),
            'steer_right_deg': ego.get_wheel_steer_angle(wheel.FR_Wheel),
            'gear': applied.gear, 'previous_command': control_fields(applied),
            'expert_action': control_fields(action), 'scene_phase': scene_phase,
        }

    def drain(self, current_frame):
        while True:
            try:
                name, data = self.queue.get_nowait()
            except Empty:
                break
            if name == 'collision':
                self.collisions.append({'frame': data.frame, 'other_actor_id': data.other_actor.id,
                                        'impulse': axes(data.normal_impulse)})
            elif self.first_frame is not None and self.first_frame <= data.frame <= self.last_frame:
                if not self.cameras and (data.frame - self.first_frame) % (WORLD_HZ // SAMPLE_HZ):
                    continue
                self.pending[data.frame][name] = data
        for frame in sorted(self.pending):
            streams = self.pending[frame]
            if self.required <= streams.keys():
                self.save(frame, streams)
            elif current_frame - frame <= 150:
                continue
            elif any(camera in streams for camera in self.cameras) or not self.cameras:
                self.expired_partial[frame] = sorted(self.required - streams.keys())
            del self.pending[frame]

    def save(self, frame, streams):
        state = self.states[frame]
        timestamp = state['timestamp_s']
        stamps = {name: streams[name].timestamp for name in self.required}
        if any(abs(value - timestamp) > 0.003 for value in stamps.values()):
            raise RuntimeError(f'Sensor timestamp mismatch at frame {frame}: {stamps}')
        name = f'{frame:08d}'
        files = {}
        for camera in self.cameras:
            image = streams[camera]
            bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
            rgb = np.ascontiguousarray(bgra[:, :, 2::-1])
            files[camera] = f'{camera}/{name}.jpg'
            Image.fromarray(rgb).save(self.output / files[camera], quality=88)
        cloud = np.frombuffer(streams['lidar'].raw_data, dtype=np.float32).reshape(-1, 4)
        files['lidar'] = f'lidar/{name}.npy'
        np.save(self.output / files['lidar'], cloud, allow_pickle=False)
        gnss, imu = streams['gnss'], streams['imu']
        vehicle = {key: value for key, value in state.items() if key not in ('timestamp_s', 'expert_action', 'scene_phase')}
        self.rows.append({'frame': frame, 'sim_time_s': timestamp, 'capture_times_s': stamps, 'files': files,
                          'vehicle': vehicle, 'gnss': {'latitude': gnss.latitude, 'longitude': gnss.longitude, 'altitude': gnss.altitude},
                          'imu': {'accelerometer_mps2': axes(imu.accelerometer), 'gyro_radps': axes(imu.gyroscope),
                                  'compass_rad': imu.compass}})

    def capture_summary(self, capture_loss, minimum_samples=80):
        self.rows.sort(key=lambda row: row['frame'])
        if len(self.rows) < minimum_samples:
            raise RuntimeError(f'Only {len(self.rows)} aligned samples')
        stride = WORLD_HZ // SAMPLE_HZ
        first_expected = self.first_frame + (self.rows[0]['frame'] - self.first_frame) % stride
        expected = set(range(first_expected, self.last_frame + 1, stride))
        actual = {row['frame'] for row in self.rows}
        if not actual <= expected:
            raise RuntimeError('Camera capture phase changed during the episode')
        missing = expected - actual
        gaps = [b['frame'] - a['frame'] for a, b in zip(self.rows, self.rows[1:])]
        max_gap = stride * (2 if capture_loss <= 0.01 else 4)
        if len(missing) / len(expected) > capture_loss or max(gaps) > max_gap:
            raise RuntimeError(f'Excessive capture loss: {len(missing)}/{len(expected)}; largest frame gap {max(gaps)}')
        return {'expected_frames': len(expected), 'dropped_frames': sorted(missing),
                'missing_streams': {frame: self.expired_partial.get(frame, sorted(self.required - self.pending.get(frame, {}).keys()))
                                    for frame in sorted(missing)}}

    def finish(self, capture_loss, minimum_samples=80):
        capture = self.capture_summary(capture_loss,minimum_samples)
        with (self.output / 'samples.jsonl').open('x') as samples, (self.output / 'labels.jsonl').open('x') as labels:
            for row in self.rows:
                frame = row['frame']
                row['navigation'] = self.navigator.update(row['gnss']['latitude'], row['gnss']['longitude'])
                row['odom'] = self.odom.update(row['sim_time_s'], row['vehicle']['speed_mps'], row['imu']['gyro_radps'][2])
                x, y, z, yaw = self.poses[frame]
                pitch, roll = self.attitudes[frame]
                row['label_pose'] = {'xyz_m':[x,y,z], 'yaw_rad':yaw, 'pitch_deg':pitch, 'roll_deg':roll}
                labels.write(json.dumps({'frame': frame, 'expert_action': self.states[frame]['expert_action'],
                                         'scene_phase': self.states[frame]['scene_phase'],
                                         'future_trajectory': self.trajectory(frame)}, allow_nan=False) + '\n')
                samples.write(json.dumps(row, allow_nan=False) + '\n')
        return capture

    def trajectory(self, frame):
        x, y, z, yaw = self.poses[frame]
        result = []
        for seconds in FUTURE_SECONDS:
            target = frame + round(seconds * WORLD_HZ)
            if target not in self.poses:
                result.append({'t_s': seconds, 'valid': False})
                continue
            xx, yy, zz, _ = self.poses[target]
            dx, dy = xx - x, yy - y
            result.append({'t_s': seconds, 'valid': True,
                           'xyz_m': [dx * math.cos(yaw) + dy * math.sin(yaw),
                                     -dx * math.sin(yaw) + dy * math.cos(yaw), zz - z],
                           'speed_mps': self.states[target]['speed_mps']})
        return result


def save_survey_poses(work, recorder, route, map_sha256):
    fields = ('speed_mps','steer_left_deg','steer_right_deg','expert_action')
    rows = [{'frame':frame,'vehicle':{key:recorder.states[frame][key] for key in fields},
             'label_pose':{'xyz_m':pose[:3],'yaw_rad':pose[3]}} for frame,pose in recorder.poses.items()]
    with (work/'survey-poses.json').open('x') as output:
        json.dump({'status':'survey_dynamics','map_sha256':map_sha256,'sim_hz':WORLD_HZ,'route':route,
                   'collision_events':recorder.collisions,'observations':rows},output,allow_nan=False)


def survey_steering_plan(plan, wheelbase, steering_limit, front_overhang, rear_offset, offset, profile=None):
    transforms = [waypoint.transform for waypoint,_ in plan]
    centers = np.asarray([[pose.location.x,pose.location.y,pose.location.z] for pose in transforms])
    headings = np.unwrap(np.deg2rad([pose.rotation.yaw for pose in transforms]))
    arc = np.r_[0.,np.maximum(.025,np.linalg.norm(np.diff(centers,axis=0),axis=1)).cumsum()]
    curvature = np.gradient(headings,arc).clip(-.24,.24)
    offsets = np.full(len(plan),offset)
    rear_tracking = profile.get('rear_tracking_m') if profile else None
    if profile:
        lane=tuple(profile['lane'])
        stations,lateral=zip(*profile['stations_and_offsets_m'],strict=True)
        target=[i for i,(wp,_) in enumerate(plan) if (wp.road_id,wp.section_id,wp.lane_id)==lane]
        if target:
            if rear_tracking:
                stations,lateral,yaw_delta=zip(*profile['kinematic_path'],strict=True)
                changes=np.interp([plan[i][0].s for i in target],stations,yaw_delta)
                headings[target] += np.deg2rad(changes)
            offsets[target] = np.interp([plan[i][0].s for i in target],stations,lateral)
            end=target[-1]
            offsets[end:] = offsets[end]*np.clip(1.-(arc[end:]-arc[end])/3.,0.,1.)
    if rear_tracking:
        rear_offset = rear_offset if 0.<=rear_offset<=wheelbase else profile['reference_rear_offset_m']
        forward = np.column_stack((np.cos(headings),np.sin(headings)))
        normal = np.column_stack((-forward[:,1],forward[:,0]))
        axle_path = centers[:,:2]+offsets[:,None]*normal-rear_offset*forward
        axle_arc = np.r_[0.,np.maximum(.025,np.linalg.norm(np.diff(axle_path,axis=0),axis=1)).cumsum()]
    wall = profile.get('wall_plane') if profile else None
    if wall:
        wall_normal = np.asarray(wall['normal'])
        wall_station = wall['offset_m']
        wall_margin = wall['min_clearance_m']
    optimized = profile.get('optimized_rear_route') if profile else None
    if optimized:
        optimized = np.asarray(optimized,dtype=float)
    progress = 0

    def steer(transform, speed):
        nonlocal progress
        position = np.asarray(axes(transform.location))
        yaw = math.radians(transform.rotation.yaw)
        if optimized is not None:
            forward = np.array([math.cos(yaw),math.sin(yaw)])
            axle = position[:2]-rear_offset*forward
            progress += int(np.linalg.norm(optimized[progress:progress+30,1:3]-axle,axis=1).argmin())
            state = optimized[progress]
            normal = np.array([-math.sin(state[3]),math.cos(state[3])])
            offset_error = float((state[1:3]-axle)@normal)
            heading_error = math.remainder(state[3]-yaw,2*math.pi)
            preview = profile.get('optimized_preview_m',.24)
            feedforward = np.interp(state[0]+preview,optimized[:,0],optimized[:,4])
            feedforward *= profile.get('optimized_steering_scale',1.)
            feedback_gain = profile.get('optimized_heading_gain',.90)
            correction = np.clip(feedback_gain*heading_error+math.atan2(1.5*offset_error,1.7),-.45,.45)
            steer_fraction = profile.get('optimized_steering_fraction',.72)
            return float(np.clip((feedforward+correction)/steering_limit,-steer_fraction,steer_fraction))
        if rear_tracking:
            forward = np.array([math.cos(yaw),math.sin(yaw)])
            axle = position[:2]-rear_offset*forward
            progress += int(np.linalg.norm(axle_path[progress:progress+24]-axle,axis=1).argmin())
            distance = axle_arc[progress]+rear_tracking
            goal = np.array([np.interp(distance,axle_arc,axis) for axis in axle_path.T])
            displacement = goal-axle
            lateral = np.dot(displacement,[-forward[1],forward[0]])
            curvature_to_goal = 2*lateral/max(.5,float(np.dot(displacement,displacement)))
            angle = math.atan(wheelbase*curvature_to_goal)
            heading_gain = profile.get('rear_heading_gain',0.)
            if heading_gain:
                expected = np.interp(axle_arc[progress]+1.,axle_arc,headings)
                angle += heading_gain*math.remainder(expected-yaw,2*math.pi)
            if wall and wall_station-float(position[:2]@wall_normal)<7.:
                maximum = min(.98,steering_limit*.72)
                candidates = np.r_[np.linspace(-.78,maximum,19),np.clip(angle,-.78,maximum)]
                predicted = np.repeat(axle[None,:],len(candidates),axis=0)
                orientation = np.full(len(candidates),yaw)
                turns = .18*np.tan(candidates)/wheelbase
                costs = .06*(candidates-angle)**2
                for step in range(1,15):
                    mid = orientation+turns/2.
                    predicted += .18*np.column_stack((np.cos(mid),np.sin(mid)))
                    orientation += turns
                    forward = np.column_stack((np.cos(orientation),np.sin(orientation)))
                    right = np.column_stack((-forward[:,1],forward[:,0]))
                    center = predicted+rear_offset*forward
                    alignment = forward@wall_normal
                    extent = 2.59*np.maximum(0.,alignment)+3.325*np.maximum(0.,-alignment)+.994*np.abs(right@wall_normal)
                    clearance = wall_station-center@wall_normal-extent
                    station = axle_arc[progress]+.18*step
                    reference = np.array([np.interp(station,axle_arc,axis) for axis in axle_path.T])
                    heading = np.interp(station,axle_arc,headings)
                    costs += (.6*np.square(predicted-reference).sum(axis=1)
                              +.9*(1.-np.cos(orientation-heading))
                              +1200.*np.square(np.maximum(0.,wall_margin-clearance)))
                angle = candidates[int(costs.argmin())]
            return float(np.clip(angle/steering_limit,-.72,.72))
        nearby = centers[progress:progress+24]
        progress += int(np.linalg.norm(nearby-position,axis=1).argmin())
        signed_offset = np.dot(position[:2]-centers[progress,:2],[-math.sin(headings[progress]),math.cos(headings[progress])])
        station = arc[progress]+(profile.get('heading_preview_m',.5) if profile else .5)
        desired_heading = np.interp(station,arc,headings)
        heading_error = math.remainder(desired_heading-yaw,2*math.pi)
        feedforward = math.atan(wheelbase*np.interp(arc[progress]+(.75 if profile else 1.15),arc,curvature))
        lateral = math.atan2((2.6 if profile else 1.25)*(offsets[progress]-signed_offset),max(speed+.55,.8))
        if profile and profile.get('track_front_clearance'):
            forward = np.array([math.cos(yaw),math.sin(yaw)])
            front = position[:2]+front_overhang*forward
            near_front = centers[progress:progress+12,:2]
            front_index = progress+int(np.linalg.norm(near_front-front,axis=1).argmin())
            normal = np.array([-math.sin(headings[front_index]),math.cos(headings[front_index])])
            front_error = offsets[front_index]-np.dot(front-centers[front_index,:2],normal)
            lateral = math.atan2(1.1*(offsets[progress]-signed_offset)+1.8*front_error,max(speed+.55,.8))
        return float(np.clip((feedforward+1.15*heading_error+lateral)/steering_limit,-.72,.72))

    return steer


def collect(args, work, *, session=None, route=None, waypoint_plan=None, map_sha256=None, planner=None):
    client, world = connect() if session is None else session
    wmap = world.get_map()
    route = json.loads(args.route.read_text()) if route is None else route
    short_survey = route.get('coverage_split')=='survey' and route.get('short_coverage_survey',False)
    anchor_count = len(route['anchors'])
    valid_anchor_count = 2<=anchor_count<=4 if short_survey else anchor_count==4
    if route['map']!='Town15' or not valid_anchor_count:
        raise ValueError('Invalid sparse GNSS anchors for the Town15 route')
    original = world.get_settings()
    if original.synchronous_mode:
        raise RuntimeError('Another client already owns the Town15 world clock')
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.no_rendering_mode = args.lidar_only
    settings.tile_stream_distance = 370
    settings.actor_active_distance = 300
    settings.deterministic_collisions = True
    old_weather = world.get_weather()
    spectator = world.get_spectator()
    old_view = spectator.get_transform()
    if planner is None:
        planner = GlobalRoutePlanner(wmap, 2.0)
    precise_stop = getattr(args,'precise_stop',False)
    if waypoint_plan is None:
        spawn = wmap.get_spawn_points()[route['spawn_index']]
        anchors = [locate(wmap, anchor) for anchor in route['anchors']]
        plan = teacher_plan(planner, anchors)
    else:
        plan = waypoint_plan
        start = plan[0][0].transform
        spawn = carla.Transform(start.location + carla.Location(z=.32), start.rotation)
    arc = route_distances(plan)
    queue = SimpleQueue()
    sensors = []
    ego = None
    crossing = None
    recorder = Recorder(work, route['anchors'], queue, args.lidar_only)
    traveled = 0.0
    try:
        world.apply_settings(settings)
        world.set_weather(getattr(carla.WeatherParameters, args.weather))
        spectator.set_transform(carla.Transform(spawn.location + carla.Location(z=17), carla.Rotation(pitch=-80)))
        bp = world.get_blueprint_library().find('vehicle.sprinter.mercedes')
        bp.set_attribute('role_name', 'hero')
        if waypoint_plan is None:
            wait_for_road(world, spawn.location)
            ego = world.spawn_actor(bp, spawn)
        else:
            offsets = (0.,.55,-.55) if precise_stop else (0.,)
            if getattr(args,'lateral_offset',0.):
                offsets = (args.lateral_offset,*offsets)
            approaches = []
            for index,(waypoint,_) in enumerate(plan[:4]):
                transform = waypoint.transform
                right = transform.get_right_vector()
                for offset in offsets:
                    location = transform.location + carla.Location(x=offset*right.x,y=offset*right.y)
                    approaches.append((index,location,transform.rotation))
            hint = plan[len(plan)//2][0].transform.location
            first = approaches[0][1]
            alternate = [point for _,point,_ in approaches[1:]]
            try:
                wait_for_road(world,first,alternate,timeout=6.)
            except RuntimeError as error:
                if 'road collision did not stream' not in str(error):
                    raise
                anchor = None
                try:
                    for _,location,rotation in approaches:
                        anchor = world.try_spawn_actor(bp,carla.Transform(location+carla.Location(z=.45),rotation))
                        if anchor is not None:
                            anchor.set_simulate_physics(False)
                            break
                    wait_for_road(world,first,alternate,timeout=25.,streaming_hint=hint)
                finally:
                    if anchor is not None:
                        anchor.destroy()
            for index,location,rotation in approaches:
                surface = road_surface_height(world,location)
                if surface is None:
                    continue
                # A waypoint can sit below Town15's streamed collision mesh.
                start = carla.Transform(carla.Location(x=location.x,y=location.y,z=max(location.z,surface)+.35),rotation)
                ego = world.try_spawn_actor(bp,start)
                if ego is not None:
                    spawn, plan = start, plan[index:]
                    arc = route_distances(plan)
                    break
            if ego is None:
                raise RuntimeError('No collision-free spawn along the expert approach')
        ego.apply_control(carla.VehicleControl(brake=1.0))
        calibration = attach(world, ego, queue, sensors, args.lidar_only)
        for _ in range(24):
            recorder.drain(world.tick())
        if args.crossing:
            crossing = PedestrianCrossing(world, wmap, route['crossing'])
        options = {'dt': DT}
        if precise_stop:
            low_speed = args.speed_kmh<=8.
            options['base_min_distance'] = .9 if low_speed else 1.1
            options['distance_ratio'] = .20 if low_speed else .25
        if getattr(args,'tight_turn',False):
            options['base_min_distance'] = args.lookahead_m or 1.6
            options['distance_ratio'] = .15
            options['lateral_control_dict'] = {'K_P':2.45,'K_I':.05,'K_D':.15,'dt':DT}
        if getattr(args,'lateral_offset',0.):
            options['offset'] = args.lateral_offset
        expert = BehaviorAgent(ego, behavior='cautious', opt_dict=options, map_inst=wmap, grp_inst=planner)
        expert.set_global_plan(plan)
        if crossing:
            expert._behavior.braking_distance = 7
        drive_snapshot = world.get_snapshot()
        if abs(drive_snapshot.find(ego.id).get_transform().location.z - spawn.location.z) > 2.0:
            raise RuntimeError('The van did not settle onto the streamed road surface')
        box = ego.bounding_box
        physics = ego.get_physics_control()
        # CARLA 1.0 exposes the wheel centers in world meters.
        wheelbase, max_steer = steering_geometry(physics)
        vehicle = {'blueprint': ego.type_id, 'dimensions_m': [2 * v for v in axes(box.extent)],
                   'wheelbase_m': wheelbase, 'wheelbase_source': 'CARLA wheel center spacing', 'mass_kg': physics.mass,
                   'max_front_steer_deg': max_steer}
        coverage_steer = None
        constrained_region = []
        slow_survey_speed = None
        ackermann_survey = False
        if getattr(args,'survey_steering',False):
            if wheelbase is None:
                raise RuntimeError('Missing van wheelbase for the physical coverage survey')
            transform=drive_snapshot.find(ego.id).get_transform()
            heading=math.radians(transform.rotation.yaw)
            wheel_xy = np.array([axes(wheel.location)[:2] for wheel in physics.wheels], dtype=float)
            rear_offset=float(np.dot(np.asarray(axes(transform.location)[:2])-wheel_xy[2:4].mean(axis=0),
                                     [math.cos(heading),math.sin(heading)]))
            vehicle['survey_rear_axle_offset_m']=rear_offset
            coverage_steer=survey_steering_plan(plan,wheelbase,math.radians(vehicle['max_front_steer_deg']),
                                               box.location.x+box.extent.x,rear_offset,args.lateral_offset,args.offset_profile)
            profile = args.offset_profile or {}
            slow_survey_speed = profile.get('junction_speed_kmh')
            ackermann_survey = profile.get('ackermann_survey',False)
            if profile.get('lane'):
                lane=tuple(profile['lane'])
                constrained_region=[waypoint.transform.location for waypoint,_ in plan
                                    if (waypoint.road_id,waypoint.section_id,waypoint.lane_id)==lane]
        goal = plan[-1][0].transform.location
        print(f'Town15, {ego.type_id}, {arc[-1]:.1f} m route, {len(route["anchors"])} GNSS anchors; collecting at {SAMPLE_HZ} Hz',
              flush=True)
        previous_position = drive_snapshot.find(ego.id).get_transform().location
        stopped_ticks = 0
        last_progress_tick = 0
        last_progress_distance = 0.
        stalled = False
        arrived = False
        max_speed = 0.0
        drive_start = time.monotonic()
        for step in range(round(args.max_sim_seconds * WORLD_HZ)):
            step_start = time.monotonic()
            snapshot = world.get_snapshot()
            actor = snapshot.find(ego.id)
            location = actor.get_transform().location
            traveled += horizontal(previous_position, location)
            previous_position = location
            speed = actor.get_velocity().length()
            max_speed = max(speed * 3.6, max_speed)
            remaining = horizontal(location, goal)
            if traveled - last_progress_distance >= 2.:
                last_progress_tick, last_progress_distance = step, traveled
            # A van that has begun rolling after the light changes is making progress,
            # even before it reaches the two-meter distance threshold.
            if (waypoint_plan is not None and remaining > 5. and speed < .25
                    and step - last_progress_tick >= 30 * WORLD_HZ):
                patience = 90 if ego.is_at_traffic_light() else 45
                if step - last_progress_tick >= patience * WORLD_HZ:
                    stalled = True
                    break
            # Cap the cautious expert to the campus speed and reduce its setpoint on approach.
            clearance_distance = min((horizontal(location,point) for point in constrained_region),default=math.inf)
            following_clearance = not constrained_region or clearance_distance < 15.
            speed_limit = args.speed_kmh if following_clearance else 11.5
            if slow_survey_speed and clearance_distance<5.:
                speed_limit = slow_survey_speed
            expert._behavior.max_speed = min(speed_limit, max(5.0, 0.85 * remaining))
            if remaining < (1.1 if precise_stop else 2.7) and traveled > 0.86 * arc[-1] and len(expert.get_local_planner().get_plan()) < 5:
                # Finish the delivery within its stopping zone; the CARLA agent supplies the brake action.
                expert.set_global_plan([])
            scene_phase = crossing.update(snapshot, location, speed) if crossing else 'normal'
            action = expert.run_step()
            if coverage_steer is not None:
                steer = coverage_steer(actor.get_transform(),speed)
                if following_clearance and remaining>1.1:
                    action.steer = steer
            if crossing:
                crossing.record_action(action.brake)
            recorder.mark(snapshot, ego, action, scene_phase)
            if ackermann_survey and clearance_distance<7. and action.brake<=.02:
                steer_angle = action.steer*math.radians(vehicle['max_front_steer_deg'])
                target=carla.VehicleAckermannControl(steer=steer_angle,steer_speed=1.,speed=speed_limit/3.6,
                                                     acceleration=.5,jerk=.75)
                ego.apply_ackermann_control(target)
            else:
                response = client.apply_batch_sync([carla.command.ApplyVehicleControl(ego.id,action)])[0]
                if response.error:
                    raise RuntimeError(response.error)
            recorder.drain(world.tick())
            if recorder.collisions:
                break
            endpoint = expert.done() or (remaining < 1.6 and traveled > 0.88 * arc[-1])
            if endpoint and remaining <= 4 and speed < 0.25:
                stopped_ticks += 1
                if stopped_ticks >= 30:
                    arrived = True
                    break
            else:
                stopped_ticks = 0
            if step and step % 200 == 0:
                print(f'{step * DT:.0f}s sim: traveled {traveled:.0f}m, goal {remaining:.1f}m, '
                      f'{len(recorder.rows)} samples, {time.monotonic() - drive_start:.0f}s wall', flush=True)
            time.sleep(max(0, 1 / args.max_wall_hz - (time.monotonic() - step_start)))
        for _ in range(28):
            recorder.drain(world.tick())
            time.sleep(0.025)
        time.sleep(0.25)
        recorder.drain(world.get_snapshot().frame)
        if route.get('coverage_split')=='survey' and recorder.poses:
            save_survey_poses(work,recorder,route,map_sha256)
        minimum_samples = 30 if route.get('short_coverage_survey') else 80
        capture = recorder.finish(args.capture_loss,minimum_samples)
        result = {'status': 'complete' if arrived and not recorder.collisions else 'failed',
                  'carla_client': client.get_client_version(), 'carla_server': client.get_server_version(),
                  'map': wmap.name, 'route': route, 'expert': 'CARLA BehaviorAgent (cautious)',
                  'sim_hz': WORLD_HZ, 'sample_hz': SAMPLE_HZ, 'samples': len(recorder.rows),
                  'sim_duration_s': recorder.rows[-1]['sim_time_s'] - recorder.rows[0]['sim_time_s'],
                  'wall_duration_s': time.monotonic() - drive_start, 'expert_plan_distance_m': arc[-1],
                  'traveled_m': traveled, 'final_distance_m': remaining, 'final_speed_mps': speed,
                  'max_speed_kmh': max_speed, 'collision_events': recorder.collisions, 'arrived': arrived,
                  'stalled': stalled,
                  'capture': capture,
                  'scene': crossing.result() if crossing else {'type': 'normal'}, 'weather': args.weather,
                  'sensor_mode': 'lidar' if args.lidar_only else 'fusion',
                  'vehicle': vehicle, 'calibration': calibration,
                  'coordinate_convention': 'CARLA local x forward, y right, z up; SI unless indicated',
                  'expert_action_timing': 'action at observation frame f is applied for the f to f+1 step',
                  'map_dependency': 'CARLA built-in topology is used transiently by the expert. No dense map is exported.'}
        if map_sha256 is not None:
            result['map_sha256'] = map_sha256
        write_json(work / 'manifest.json', result)
        if result['status'] != 'complete':
            raise RuntimeError(f'Episode failed: arrived={arrived}, stalled={stalled}, goal={remaining:.1f}m, '
                               f'collision events={len(recorder.collisions)}')
        print(f'Complete: {len(recorder.rows)} samples, {traveled:.1f} m, stopped {remaining:.2f} m from goal', flush=True)
    finally:
        for sensor in reversed(sensors):
            sensor.stop()
            sensor.destroy()
        if ego is not None:
            ego.destroy()
        if crossing is not None:
            crossing.walker.destroy()
        spectator.set_transform(old_view)
        world.set_weather(old_weather)
        world.apply_settings(original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-sim-seconds', type=float, default=135)
    parser.add_argument('--max-wall-hz', type=float, default=18, help='Limit real-time simulation ticks to avoid camera backlogs')
    parser.add_argument('--capture-loss', type=float, default=0.01)
    parser.add_argument('--speed-kmh', type=float, default=18)
    parser.add_argument('--crossing', action='store_true')
    parser.add_argument('--lidar-only', action='store_true', help='Use a CPU-only CARLA server without camera sensors')
    parser.add_argument('--weather', choices=['ClearNoon', 'CloudyNoon', 'ClearSunset'], default='ClearNoon')
    args = parser.parse_args()
    if args.max_wall_hz <= 0 or args.max_sim_seconds < 10:
        parser.error('Wall scheduling must be positive and the route budget at least 10 simulated seconds')
    if not 0 <= args.capture_loss <= 0.05 or not 5 <= args.speed_kmh <= 20:
        parser.error('Capture loss must be between 0 and 0.05 and speed between 5 and 20 km/h')
    if args.output.exists():
        parser.error(f'Dataset already exists: {args.output}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'.{args.output.name}-partial-', dir=args.output.parent))
    print(f'Collection staging folder: {work}', flush=True)
    # Convert Docker stop into an exception so the collector can release its actors.
    signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    collect(args, work)
    if args.output.exists():
        raise FileExistsError(args.output)
    work.rename(args.output)


if __name__ == '__main__':
    main()
