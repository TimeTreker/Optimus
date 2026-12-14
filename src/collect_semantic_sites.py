"""Record geographically separated Town15 approaches for semantic vector learning."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from queue import SimpleQueue
import tempfile
import time
from types import SimpleNamespace

import carla
import numpy as np
from PIL import Image
from agents.navigation.controller import VehiclePIDController
from shapely.geometry import LineString
from shapely.ops import unary_union

from campus_route import connect
from collect import Recorder, SAMPLE_HZ, attach, axes, camera_rig, write_json
from export_road_context import RoadContext, marking_runs
from vehicle_common import DT, WORLD_HZ


SCHEMA = 'town15-semantic-sensors/v1'
SEPARATION_M = 68
WEATHER = ('ClearNoon', 'CloudyNoon', 'ClearSunset')


def angle(delta):
    return (delta + 180) % 360 - 180


def walk(point, direction, count):
    result = []
    for _ in range(count):
        neighbors = getattr(point, direction)(2.)
        if not neighbors:
            break
        current = point.transform.rotation.yaw
        point = min(neighbors, key=lambda candidate: abs(angle(candidate.transform.rotation.yaw - current)))
        result.append(point)
    return result


def approach(road, xyz):
    point = road.get_waypoint(carla.Location(*(float(value) for value in xyz)))
    if point is None or point.transform.location.distance(carla.Location(*(float(value) for value in xyz))) > 11:
        return None
    previous, following = walk(point, 'previous', 16), walk(point, 'next', 10)
    if len(previous) < 12 or len(following) < 8:
        return None
    transforms = [wp.transform for wp in [*reversed(previous), point, *following]]
    return [[*axes(t.location), t.rotation.yaw, t.rotation.pitch, t.rotation.roll] for t in transforms]


def historical_tracks(road, directories):
    tracks = []
    for directory in directories:
        with (directory/'samples.jsonl').open() as source:
            fixes = [json.loads(line)['gnss'] for line in source]
        locations = [road.geolocation_to_transform(carla.GeoLocation(f['latitude'], f['longitude'], f['altitude']))
                     for f in fixes[::3]]
        tracks.append(LineString([(p.x, p.y) for p in locations]))
    return unary_union(tracks)


def plan_sites(context, legacy, counts):
    centers = []
    for item in context.objects:
        if item['kind'] in {'stop_line','crosswalk'} and item['world'] is not None:
            centers.append((item['id'], item['kind'], item['world'].mean(0)))
    for key, lane in context.lanes.items():
        for side, (points, styles) in enumerate(zip((lane.left,lane.right),lane.markings)):
            for start, end, (kind, _) in marking_runs(styles, 0, len(points)):
                if kind == 'solidsolid' and end - start >= 4:
                    label = '-'.join(map(str, (*key, side, start)))
                    centers.append((label, 'double_solid', points[(start+end)//2]))
    geometry = np.array([target for _, _, target in centers])
    known = historical_tracks(context.map, legacy)
    candidates = []
    for id, kind, location in centers:
        path = approach(context.map, location)
        if path is None:
            continue
        coords = np.asarray(path)[:, :2]
        line = LineString(coords)
        total = line.length
        if total < 43 or total > 58:
            continue
        distance = np.linalg.norm(coords[:, None] - geometry[None, :, :2], axis=2)
        visible = sorted({centers[i][1] for i in np.flatnonzero(distance.min(0) < 14)})
        candidates.append((id,kind,location,path,line,visible))

    # Reserve rare-event sites for both evaluation splits before filling training.
    picked = {name: [] for name in ('test', 'validation', 'train')}
    double_sites = [site for site in candidates if site[1] == 'double_solid']
    pairs = [(a[4].distance(b[4]),a[0],b[0],a,b) for a in double_sites for b in double_sites
             if a[4].distance(b[4]) >= SEPARATION_M and b[4].distance(known) >= SEPARATION_M]
    if pairs:
        _,_,_,train_double,test_double=max(pairs,key=lambda pair:pair[:3])
        picked['train'].append(train_double)
        picked['test'].append(test_double)

    def choose(split, desired):
        available = []
        for candidate in candidates:
            id, kind, location, _, line, visible = candidate
            if split != 'train' and line.distance(known) < SEPARATION_M:
                continue
            if any(id==old[0] or line.distance(old[4]) < (25 if name==split else SEPARATION_M)
                   for name, group in picked.items() for old in group):
                continue
            available.append((int(kind == desired), int(desired in visible), len(visible), id, candidate))
        if available:
            picked[split].append(max(available, key=lambda option: option[:-1])[-1])

    for split in ('test','train','validation','train','test','train','validation'):
        choose(split,'stop_line')
    for split, count in zip(('test', 'validation', 'train'), (counts[2],counts[1],counts[0])):
        for step in range(max(0,count-len(picked[split]))):
            choose(split,('crosswalk','crosswalk','stop_line')[step%3])

    sites = []
    for split in ('train', 'validation', 'test'):
        for i, (id, kind, center, path, _, visible) in enumerate(picked[split], 1):
            sites.append({'id':f'{split}-{i:02d}', 'split':split, 'target_id':id,
                          'target_kind':kind, 'site_xyz_m':center.tolist(), 'nearby_types':visible,
                          'path':path, 'weather':WEATHER[(i-1)%len(WEATHER)]})
    if any(len(picked[split]) < count for split,count in zip(('train','validation','test'), (9,4,5))):
        raise RuntimeError(f'Insufficient site coverage: { {s:len(v) for s,v in picked.items()} }')
    print('Site coverage:', {s:dict(Counter(c[1] for c in sites_for_split)) for s,sites_for_split in picked.items()}, flush=True)
    return sites


def trajectory(site):
    path = np.array(site['path'])
    distance = np.r_[0, np.linalg.norm(np.diff(path[:, :2], axis=0),axis=1).cumsum()]
    path[:, 3] = np.rad2deg(np.unwrap(np.deg2rad(path[:,3])))
    query = np.linspace(0, distance[-1], int(distance[-1]/(4.95*DT)) + 1)
    return np.column_stack([np.interp(query, distance, column) for column in path.T])


def pose(state):
    x,y,z,yaw,pitch,roll = (float(v) for v in state)
    return carla.Transform(carla.Location(x=x,y=y,z=z+.10),carla.Rotation(yaw=yaw,pitch=pitch,roll=roll))


def wait_for_approach(world, path, *, retry_near_middle=False):
    """Warm the tiles around the sweep, allowing an untagged seam at its start."""
    labels = {carla.CityObjectLabel.Roads,carla.CityObjectLabel.RoadLines,
              carla.CityObjectLabel.Ground,carla.CityObjectLabel.Terrain}
    probes = [pose(path[i]).location for i in (0,len(path)//4,len(path)//2,3*len(path)//4,len(path)-1)]
    start = time.monotonic()
    deadline = start + 35
    while time.monotonic()<deadline:
        if retry_near_middle and time.monotonic() - start > 8:
            world.get_spectator().set_transform(carla.Transform(
                probes[2] + carla.Location(z=17), carla.Rotation(pitch=-80)))
            retry_near_middle = False
        world.tick()
        for point in probes:
            hits = world.cast_ray(point+carla.Location(z=4),point+carla.Location(z=-4))
            if any(hit.label in labels and abs(hit.location.z-point.z)<2 for hit in hits):
                return
        time.sleep(.15)
    raise RuntimeError('No streamed road surface along the planned approach')


def attach_scene_masks(world, ego, queue, sensors):
    """Attach a semantic twin to each RGB sensor, with identical clock and intrinsics."""
    for name, kind, mount, attributes in camera_rig(ego):
        if kind != 'sensor.camera.rgb':
            continue
        bp = world.get_blueprint_library().find('sensor.camera.semantic_segmentation')
        for key in ('sensor_tick', 'image_size_x', 'image_size_y', 'fov'):
            bp.set_attribute(key, attributes[key])
        x, y, z, yaw, pitch = mount
        transform = carla.Transform(carla.Location(x=x,y=y,z=z), carla.Rotation(yaw=yaw,pitch=pitch))
        camera = world.spawn_actor(bp, transform, attach_to=ego, attachment_type=carla.AttachmentType.Rigid)
        sensors.append(camera)
        camera.listen(lambda frame, stream='semantic_'+name: queue.put((stream, frame)))


class SiteRecorder(Recorder):
    def __init__(self, output, anchors, queue, *, signal_actors=None, masks=False):
        super().__init__(output, anchors, queue)
        self.signal_actors = signal_actors
        self.signal_states = {}
        self.masks = masks
        if masks:
            for view in self.cameras:
                self.required.add('semantic_'+view)
                (self.output/('semantic_'+view)).mkdir()

    def save(self, frame, streams):
        super().save(frame, streams)
        if not self.masks:
            return
        for view in self.cameras:
            key = 'semantic_'+view
            image = streams[key]
            other = streams[view]
            if ((image.height, image.width) != (other.height, other.width)
                    or abs(image.timestamp - other.timestamp) > 1e-6
                    or np.max(np.abs(np.subtract(image.transform.get_matrix(), other.transform.get_matrix()))) > .003):
                raise RuntimeError(f'Semantic camera mismatch {view}/{frame}')
            pixels = np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)[:, :, 2]
            if pixels.max() > 29:
                raise RuntimeError('Unrecognized semantic class in Town15')
            path = f'{key}/{frame:08d}.png'
            Image.fromarray(pixels).save(self.output/path, compress_level=2)
            self.rows[-1]['files'][key] = path

    def mark(self, snapshot, ego):
        frame = snapshot.frame
        if self.first_frame is None:
            self.first_frame = frame
        self.last_frame = frame
        state = snapshot.find(ego.id)
        transform = state.get_transform()
        rotation = transform.rotation
        self.poses[frame] = (*axes(transform.location), math.radians(rotation.yaw), rotation.pitch, rotation.roll)
        self.states[frame] = {'timestamp_s': snapshot.timestamp.elapsed_seconds,
                              'speed_mps':state.get_velocity().length()}
        if self.signal_actors is not None:
            self.signal_states[frame] = [
                {'opendrive_id':identifier, 'actor_id':light.id, 'xyz_m':axes(location),
                 'state':str(light.get_state()).lower()}
                for light, identifier, location in self.signal_actors if location.distance(transform.location) <= 55.]

    def finish(self, capture_loss):
        capture = self.capture_summary(capture_loss)
        x0,y0,_,heading,_,_ = self.poses[self.rows[0]['frame']]
        c,s = math.cos(heading), math.sin(heading)
        with (self.output/'samples.jsonl').open('x') as out:
            for row in self.rows:
                x,y,z,yaw,pitch,roll = self.poses[row['frame']]
                row['label_pose'] = {'xyz_m':[x,y,z], 'yaw_rad':yaw, 'pitch_deg':pitch, 'roll_deg':roll}
                dx,dy = x-x0,y-y0
                row['odom'] = {'x_m':dx*c+dy*s, 'y_m':-dx*s+dy*c,
                               'yaw_rad':math.radians(angle(math.degrees(yaw-heading)))}
                if self.masks:
                    row['odom'] = self.odom.update(row['sim_time_s'], row['vehicle']['speed_mps'],
                                                   row['imu']['gyro_radps'][2])
                if self.signal_actors is not None:
                    row['signals'] = self.signal_states[row['frame']]
                out.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
        return capture


def drive_recording(world, ego, path, recorder, max_wall_hz):
    """Follow lane poses with throttle and steering while recording measured motion."""
    anchors = [pose(point) for point in path]
    coords = np.asarray(path)[:, :2]
    controller = VehiclePIDController(
        ego, args_lateral={'K_P':1.25,'K_D':.17,'K_I':.025,'dt':DT},
        args_longitudinal={'K_P':.9,'K_D':.05,'K_I':.05,'dt':DT}, max_steering=.65)
    furthest = 0
    for step in range(35 * WORLD_HZ):
        tick = time.monotonic()
        location = ego.get_location()
        here = np.array([location.x,location.y])
        last = min(furthest + 7, len(coords))
        furthest += int(np.argmin(np.linalg.norm(coords[furthest:last] - here, axis=1)))
        if np.linalg.norm(coords[-1] - here) < 2.65 and furthest >= len(coords) - 3:
            break
        if step > 7 * WORLD_HZ and furthest < 2:
            break
        next_point = anchors[min(furthest + 3, len(anchors) - 1)]
        speed = 15. if furthest < len(anchors) - 5 else 10.
        ego.apply_control(controller.run_step(speed, SimpleNamespace(transform=next_point)))
        frame = world.tick()
        recorder.mark(world.get_snapshot(), ego)
        recorder.drain(frame)
        time.sleep(max(0,1/max_wall_hz-(time.monotonic()-tick)))
    ego.apply_control(carla.VehicleControl(brake=1.))
    distance = float(np.linalg.norm(np.diff(coords[:furthest+1], axis=0), axis=1).sum())
    if furthest < len(coords) - 4 or distance < 35.:
        raise RuntimeError(f'Physical vehicle reached only {distance:.1f} m of its survey approach')
    return round(distance, 2)


def record(world, client, root, sites, map_hash, max_wall_hz, *, drive=False, signal_ids=None):
    if drive and len(sites) > 1:
        failures = {}
        for site in sites:
            try:
                record(world, client, root, [site], map_hash, max_wall_hz, drive=True,
                       signal_ids=signal_ids)
            except RuntimeError as error:
                failures[site['id']] = str(error)
                print('Physical capture failed:', site['id'], error, flush=True)
        if len(failures) == len(sites):
            raise RuntimeError(f'No requested physical captures completed: {failures}')
        return
    original = world.get_settings()
    if original.synchronous_mode:
        raise RuntimeError('Another client already owns the Town15 clock')
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.no_rendering_mode = False
    settings.tile_stream_distance = 370
    settings.actor_active_distance = 300
    old_spectator = world.get_spectator().get_transform()
    old_weather = world.get_weather()
    queue, sensors, ego = SimpleQueue(), [], None
    try:
        world.apply_settings(settings)
        first = pose(sites[0]['path'][0])
        world.get_spectator().set_transform(carla.Transform(first.location + carla.Location(z=17),carla.Rotation(pitch=-80)))
        wait_for_approach(world,sites[0]['path'],retry_near_middle=drive)
        bp = world.get_blueprint_library().find('vehicle.sprinter.mercedes')
        bp.set_attribute('role_name','hero')
        for waypoint in sites[0]['path'][::4]:
            ego = world.try_spawn_actor(bp,pose(waypoint))
            if ego is not None:
                break
        if ego is None:
            raise RuntimeError('The collection van could not spawn along the approach')
        if drive:
            ego.apply_control(carla.VehicleControl(brake=1.))
        else:
            ego.set_simulate_physics(False)
        calibration = attach(world,ego,queue,sensors)
        masks = bool(sites[0].get('pixel_labels'))
        if masks:
            attach_scene_masks(world, ego, queue, sensors)
        vehicles = {'blueprint': ego.type_id, 'dimensions_m':[2*v for v in axes(ego.bounding_box.extent)]}
        for site in sites:
            destination = root/site['split']/site['id']
            if (destination/'manifest.json').is_file():
                continue
            destination.parent.mkdir(exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix=f".{site['id']}-partial-",dir=destination.parent))
            signal_actors = None
            if signal_ids is not None:
                signal_actors = [(light, identifier, light.get_location()) for identifier in signal_ids
                                 if (light := world.get_traffic_light_from_opendrive_id(identifier)) is not None]
            recorder = SiteRecorder(work,None,queue,signal_actors=signal_actors,masks=masks)
            sequence = trajectory(site)
            spawn = pose(sequence[0])
            if not drive:
                ego.set_transform(spawn)
            world.set_weather(getattr(carla.WeatherParameters,site['weather']))
            world.get_spectator().set_transform(carla.Transform(spawn.location + carla.Location(z=17),carla.Rotation(pitch=-80)))
            if not drive:
                wait_for_approach(world,site['path'])
            for _ in range(14):
                recorder.drain(world.tick())
                time.sleep(.016)
            start = time.monotonic()
            if drive:
                distance = drive_recording(world, ego, site['path'], recorder, max_wall_hz)
            else:
                for state in sequence:
                    tick = time.monotonic()
                    ego.set_transform(pose(state))
                    frame = world.tick()
                    recorder.mark(world.get_snapshot(),ego)
                    recorder.drain(frame)
                    time.sleep(max(0,1/max_wall_hz-(time.monotonic()-tick)))
            for _ in range(18):
                recorder.drain(world.tick())
                time.sleep(.025)
            recorder.drain(world.get_snapshot().frame)
            capture = recorder.finish(.04)
            metadata = {'schema':SCHEMA,'status':'complete','map':world.get_map().name,
                        'route':{'id':site['id']}, 'site':site, 'carla_version':client.get_server_version(),
                        'sample_hz':SAMPLE_HZ,'sim_hz':WORLD_HZ,'samples':len(recorder.rows),
                        'capture':capture,'calibration':calibration,'vehicle':vehicles,'map_sha256':map_hash,
                        'label_pose_source':'same-frame simulator ego transform',
                        'odometry_source':('relative simulated vehicle motion' if drive
                                           else 'relative motion along scripted driving-lane sweeps')}
            if drive:
                metadata.update(recording_motion='physics-vehicle-pid', along_route_m=distance,
                                collision_events=recorder.collisions)
            if masks:
                metadata.update(odometry_source='IMU gyro z and vehicle speed',
                                segmentation='CARLA 1.0 raw semantic IDs, same transform and timestamp as RGB')
            if signal_ids is not None:
                metadata['signal_state_source'] = 'CARLA traffic light state at the sensor frame'
            write_json(work/'manifest.json',metadata)
            work.rename(destination)
            print(site['split'],site['id'],site['target_kind'],len(recorder.rows),'frames,',
                  round(time.monotonic()-start,1),'wall s',flush=True)
    finally:
        for sensor in reversed(sensors):
            sensor.stop()
            sensor.destroy()
        if ego is not None:
            ego.destroy()
        world.get_spectator().set_transform(old_spectator)
        world.set_weather(old_weather)
        world.apply_settings(original)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--legacy',type=Path,nargs='+',required=True)
    parser.add_argument('--counts',type=int,nargs=3,default=[17,4,6],metavar=('TRAIN','VALIDATION','TEST'))
    parser.add_argument('--limit',type=int)
    parser.add_argument('--max-wall-hz',type=float,default=34.)
    args=parser.parse_args()
    if min(args.counts) < 1 or (args.limit is not None and args.limit < 1) or args.max_wall_hz <= 0:
        parser.error('Site counts and capture limits must be positive')
    context=RoadContext(args.map.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    catalog=args.output/'sites.json'
    if not catalog.exists():
        sites=plan_sites(context,args.legacy,args.counts)
        with catalog.open('x') as out:
            json.dump({'map_sha256':context.map_sha256,'split_separation_m':SEPARATION_M,'sites':sites},out,indent=2)
    plan=json.loads(catalog.read_text())
    if plan['map_sha256']!=context.map_sha256:
        raise ValueError('Site plan map mismatch')
    pending=[site for site in plan['sites'] if not (args.output/site['split']/site['id']/'manifest.json').exists()]
    if pending:
        client,world=connect()
        record(world,client,args.output,pending[:args.limit],context.map_sha256,args.max_wall_hz)


if __name__=='__main__':
    main()
