"""Render synchronized RGB and CARLA semantic labels along audited Town15 trajectories."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue

import carla
import numpy as np
from PIL import Image
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from audit_town15_element_collection import read_frozen_test
from campus_route import connect
from collect import CAMERAS, axes
from collect_semantic_sites import wait_for_approach
from collect_traffic_supervision import STREAMS, attach_views, image_data
from town15_fit_cache import atomic_json
from train_town15_reviewed_perception import MONITOR_ROUTES
from vehicle_common import DT


VIEWS = tuple((camera, kind) for camera in CAMERAS for kind in ('rgb', 'semantic'))


def read_route(folder):
    meta = json.loads((folder / 'manifest.json').read_text())
    rows = [json.loads(line) for line in (folder / 'samples.jsonl').read_text().splitlines()]
    trace = LineString([row['label_pose']['xyz_m'][:2] for row in rows])
    return meta, rows, trace


def complete_test_attitude(rows, site):
    """Recover legacy test pitch and roll from its frozen capture trajectory."""
    track = np.asarray(site['path'],dtype=float)
    starts, deltas = track[:-1,:3], np.diff(track[:,:3],axis=0)
    lengths = np.square(deltas).sum(1).clip(.0001)
    for original in rows:
        label = original['label_pose']
        if 'pitch_deg' in label and 'roll_deg' in label:
            yield original
            continue
        position = np.asarray(label['xyz_m'])
        along = (np.einsum('ij,ij->i',position-starts,deltas)/lengths).clip(0.,1.)
        closest = int(np.square(position-starts-along[:,None]*deltas).sum(1).argmin())
        pitch,roll = track[closest,4:6] + along[closest]*(track[closest+1,4:6]-track[closest,4:6])
        yield {**original, 'label_pose': {**label, 'pitch_deg': float(pitch), 'roll_deg': float(roll)}}


def trajectories(args, lock):
    frozen = read_frozen_test(args.test, lock)
    plan = json.loads((args.collection / 'plan.json').read_text())
    if plan['map_sha256'] != lock['map_sha256']:
        raise ValueError('The capture plan and frozen sites belong to different maps')
    keepout = plan['split_separation_m']
    fit_val_gap = 25.
    if args.split == 'test':
        for name in sorted(lock['sites']):
            meta, rows, _ = read_route(args.test / name)
            if meta['map_sha256'] != lock['map_sha256'] or meta['site']['split'] != 'test':
                raise ValueError(f'Unexpected test provenance for {name}')
            yield name, 'test', meta, list(complete_test_attitude(rows[::args.stride],meta['site'])), 0.
        return
    active = []
    for manifest in sorted((args.collection / 'captures/train').glob('*/manifest.json')):
        meta, rows, trace = read_route(manifest.parent)
        name = meta['route']['id']
        if (name != manifest.parent.name or meta['status'] != 'complete' or not meta['arrived']
                or meta['collision_events'] or len(rows) != meta['samples']
                or meta['map_sha256'] != lock['map_sha256'] or meta['route']['coverage_split'] != 'train'
                or trace.distance(frozen) < keepout):
            raise ValueError(f'Ineligible source trajectory {name}')
        active.append((name, meta, rows, trace))
    if {item[0] for item in active} != {site['expert_route_id'] for site in plan['sites']}:
        raise ValueError('Expected all audited training trajectories')
    reserved = unary_union([trace for name, _, _, trace in active if name[-2:] in MONITOR_ROUTES])
    for name, meta, rows, trace in active:
        phase = 'validation' if name[-2:] in MONITOR_ROUTES else 'fit'
        positions = []
        for row in rows[::args.stride]:
            position = row['label_pose']['xyz_m']
            if phase == 'fit' and Point(position[:2]).distance(reserved) < fit_val_gap:
                continue
            if not positions or np.linalg.norm(np.subtract(position, positions[-1]['label_pose']['xyz_m'])) >= .70:
                positions.append(row)
        if positions:
            yield name, phase, meta, positions, float(trace.distance(frozen))


def pose(row):
    label = row['label_pose']
    return carla.Transform(carla.Location(*label['xyz_m']), carla.Rotation(
        yaw=math.degrees(label['yaw_rad']), pitch=label['pitch_deg'], roll=label['roll_deg']))


def warm_stream(world, rows, ego=None):
    first = pose(rows[0])
    if ego is not None:
        ego.set_transform(first)
    spectator = world.get_spectator()
    spectator.set_transform(carla.Transform(first.location + carla.Location(z=16), carla.Rotation(pitch=-80)))
    path = [(*row['label_pose']['xyz_m'], math.degrees(row['label_pose']['yaw_rad']),
             row['label_pose']['pitch_deg'], row['label_pose']['roll_deg']) for row in rows]
    try:
        wait_for_approach(world, path, retry_near_middle=True)
    except RuntimeError:
        # Some streamed approaches have no tagged road return. The image packet
        # check below still requires visible scene geometry before retaining a route.
        world.tick()
    spectator.set_transform(carla.Transform(first.location + carla.Location(z=16), carla.Rotation(pitch=-80)))


def local_actors(world, rows, index):
    """Populate a bounded set of nearby vehicles and sidewalk pedestrians."""
    rng = np.random.default_rng(1500 + index)
    road = world.get_map()
    library = world.get_blueprint_library()
    trace = LineString([row['label_pose']['xyz_m'][:2] for row in rows])
    if trace.length < 1.:
        return []
    start = pose(rows[0]).location
    vehicles = [bp for name in ('vehicle.audi.tt', 'vehicle.tesla.model3', 'vehicle.carlamotors.carlacola',
                                'vehicle.mercedes.coupe') for bp in library.filter(name)]
    walkers = sorted(library.filter('walker.pedestrian.*'), key=lambda bp: bp.id)
    actors = []
    candidates = [place for place in road.get_spawn_points()
                  if abs(place.location.z - start.z) < 9.
                  and 4.5 < trace.distance(Point(place.location.x, place.location.y)) < 25.
                  and place.location.distance(start) < 100.]
    for offset in rng.permutation(len(candidates))[:12]:
        if not vehicles or len(actors) >= 5:
            break
        actor = world.try_spawn_actor(vehicles[int(rng.integers(len(vehicles)))], candidates[offset])
        if actor:
            actor.set_simulate_physics(False)
            actors.append(actor)
    if walkers:
        for offset in np.linspace(0, len(rows)-1, 9, dtype=int):
            local = pose(rows[offset])
            wp = road.get_waypoint(local.location, project_to_road=True,
                                   lane_type=carla.LaneType.Sidewalk)
            placements = []
            if wp is not None and wp.transform.location.distance(local.location) < 13.:
                placements.append(wp.transform)
            right = local.get_right_vector()
            for sides in (3.7, -3.7, 5.5, -5.5):
                position = local.location + carla.Location(x=right.x*sides,y=right.y*sides)
                if trace.distance(Point(position.x,position.y)) < 2.8:
                    continue
                hits = world.cast_ray(position+carla.Location(z=4),position+carla.Location(z=-3))
                for hit in hits:
                    if abs(hit.location.z-local.location.z) < 2 and hit.label in (
                            carla.CityObjectLabel.Sidewalks, carla.CityObjectLabel.Ground, carla.CityObjectLabel.Roads):
                        placements.append(carla.Transform(hit.location, local.rotation))
                        break
            for position in placements:
                if any(actor.get_location().distance(position.location) < 3.5 for actor in actors):
                    continue
                placement = carla.Transform(position.location + carla.Location(z=.5), position.rotation)
                actor = world.try_spawn_actor(walkers[int(rng.integers(len(walkers)))], placement)
                if actor:
                    actors.append(actor)
                    break
    return actors


def write_frame(folder, route, source, phase, packet):
    time = packet['front', 'rgb'].timestamp
    files, counts = {}, Counter()
    for view in CAMERAS:
        rgb, semantic = (packet[view, kind] for kind in ('rgb', 'semantic'))
        if (abs(time - rgb.timestamp) > 1.e-6 or abs(time - semantic.timestamp) > 1.e-6 or
                np.max(np.abs(np.subtract(rgb.transform.get_matrix(), semantic.transform.get_matrix()))) > .003):
            raise ValueError(f'The RGB and semantic transforms or capture times differ at {route}/{rgb.frame}/{view}')
        pixels = image_data(semantic)[:, :, 2]
        if pixels.max() > 29:
            raise ValueError('Unexpected label outside the CARLA 1.0 semantic taxonomy')
        counts.update({int(i): int(n) for i, n in enumerate(np.bincount(pixels.ravel())) if n})
        frame_dir = Path(f'{source["frame"]:08d}')
        (folder / frame_dir).mkdir(exist_ok=True)
        image_path, mask_path = (frame_dir / f'{view}.{ext}' for ext in ('jpg', 'png'))
        Image.fromarray(image_data(rgb)[..., 2::-1]).save(folder / image_path, quality=91, subsampling=0)
        Image.fromarray(pixels).save(folder / mask_path, compress_level=2)
        files[view] = {'rgb': str(image_path), 'mask': str(mask_path)}
    background = counts[0] + counts[11]
    if (sum(counts.values()) - background) / sum(counts.values()) < .05:
        raise ValueError(f'Streamed scene is missing at {route}/{source["frame"]}')
    return {'route': route, 'split': phase, 'source_frame': source['frame'], 'render_frame': rgb.frame,
            'sim_time_s': time, 'files': files, 'pose': source['label_pose']}, counts


def sweep(world, ego, queue, directory, route, phase, rows, workers):
    pending, writes = {}, []
    wanted = set(VIEWS)

    def consume(item):
        key, image = item
        if image.frame not in pending:
            return
        source, bundle = pending[image.frame]
        bundle[key] = image
        if bundle.keys() == wanted:
            writes.append(workers.submit(write_frame, directory, route, source, phase, bundle))
            del pending[image.frame]

    def drain():
        while not queue.empty():
            consume(queue.get_nowait())

    for row in rows:
        ego.set_transform(pose(row))
        frame = world.tick()
        pending[frame] = row, {}
        drain()
        while len(pending) > 10:
            try:
                consume(queue.get(timeout=6.))
            except Empty as error:
                raise RuntimeError(f'Camera packet stalled on {route}; missing views {wanted - pending[min(pending)][1].keys()}') from error
    for _ in range(10):
        if not pending:
            break
        world.tick()
        drain()
    while pending:
        try:
            consume(queue.get(timeout=8.))
        except Empty as error:
            raise RuntimeError(f'{route} is missing {len(pending)} complete camera packets') from error
    result, counts = [], Counter()
    for future in writes:
        row, pixel_counts = future.result()
        result.append(row)
        counts.update(pixel_counts)
    if len(result) != len(rows):
        raise ValueError(f'Incomplete scan for {route}')
    return sorted(result, key=lambda row: row['source_frame']), counts


def capture(args):
    lock = json.loads((args.collection / 'heldout-lock.json').read_text())
    specs = list(trajectories(args, lock))
    if args.route:
        specs = [spec for spec in specs if spec[0] == args.route]
    if args.limit:
        specs = [(name, split, meta, rows[:args.limit], gap) for name, split, meta, rows, gap in specs]
    if not specs or any(len(spec[3]) < 2 for spec in specs):
        raise ValueError('No trajectories with at least two poses')
    client, world = connect()
    fingerprint = sha256(world.get_map().to_opendrive().encode()).hexdigest()
    if fingerprint != lock['map_sha256']:
        raise ValueError('Loaded world differs from the immutable split')
    args.output.mkdir(exist_ok=True)
    original = world.get_settings()
    if original.synchronous_mode:
        raise RuntimeError('Another client owns the Town15 clock')
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.no_rendering_mode = False
    settings.tile_stream_distance = 400.
    settings.actor_active_distance = 300.
    actors, queue = [], SimpleQueue()
    route_reports = []
    try:
        world.apply_settings(settings)
        first = specs[0][3]
        warm_stream(world, first)
        blueprint = world.get_blueprint_library().find('vehicle.sprinter.mercedes')
        blueprint.set_attribute('role_name', 'segmentation_capture')
        ego = world.spawn_actor(blueprint, pose(first[0]))
        actors.append(ego)
        ego.set_simulate_physics(False)
        # Reuse the project rig and only request the two image streams needed for labels.
        calibration = attach_views(world, ego, CAMERAS, queue, actors,
                                   streams={name: STREAMS[name] for name in ('rgb', 'semantic')})
        with ThreadPoolExecutor(max_workers=5) as workers:
            for number, (route, phase, meta, rows, gap) in enumerate(specs):
                directory = args.output / route
                weather = meta.get('weather') or meta.get('site', {}).get('weather') or 'ClearNoon'
                if (directory / 'manifest.json').is_file():
                    completed = json.loads((directory / 'manifest.json').read_text())
                    if (completed['source_frames'] == [row['frame'] for row in rows] and completed['split'] == phase
                            and completed['map_sha256'] == fingerprint and completed['weather'] == weather):
                        route_reports.append(completed)
                        continue
                    raise ValueError(f'Existing capture parameters differ for {route}')
                directory.mkdir(exist_ok=True)
                world.set_weather(getattr(carla.WeatherParameters, weather))
                warm_stream(world, rows, ego)
                nearby = local_actors(world, rows, int(route[-2:])) if phase != 'test' else []
                try:
                    for _ in range(5):
                        world.tick()
                    while not queue.empty():
                        queue.get_nowait()
                    frames, counts = sweep(world, ego, queue, directory, route, phase, rows, workers)
                finally:
                    for actor in nearby:
                        actor.destroy()
                record = {'route': route, 'split': phase, 'frames': len(frames), 'camera_images': len(frames)*len(CAMERAS),
                          'min_distance_to_frozen_sites_m': round(gap, 3), 'weather': weather, 'map_sha256': fingerprint,
                          'semantic_pixel_counts': dict(counts), 'source_frames': [row['frame'] for row in rows],
                          'staged_actors': len(nearby)}
                atomic_json(directory / 'frames.json', frames)
                atomic_json(directory / 'manifest.json', record)
                route_reports.append(record)
                print(json.dumps({**record, 'source_frames': len(rows), 'routes_done': number+1,
                                  'routes_total': len(specs)}), flush=True)
        atomic_json(args.output / 'manifest.json', {
            'schema': 'town15-segmentation/v1', 'map_sha256': fingerprint, 'carla_version': client.get_server_version(),
            'calibration': calibration, 'frozen_site_hashes_verified': True, 'routes': route_reports,
            'stride': args.stride, 'source': 'synchronized RGB and native semantic rerender of source poses',
        })
    finally:
        for actor in reversed(actors):
            if isinstance(actor, carla.Sensor) and actor.is_listening:
                actor.stop()
            actor.destroy()
        world.apply_settings(original)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('collection', 'test', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--split', choices=('development', 'test'), default='development')
    parser.add_argument('--stride', type=int, default=3)
    parser.add_argument('--route')
    parser.add_argument('--limit', type=int)
    arguments = parser.parse_args()
    if arguments.stride < 1 or (arguments.limit is not None and arguments.limit < 2):
        parser.error('Use a positive stride and at least two poses')
    capture(arguments)
