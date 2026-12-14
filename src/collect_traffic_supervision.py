"""Capture frame-matched RGB, semantic IDs, depth, and light states for Town15 labeling."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import tempfile

import carla
import numpy as np
from PIL import Image

from campus_route import connect
from collect import CAMERAS, axes, camera_rig, write_json
from collect_semantic_sites import pose, trajectory, wait_for_approach
from vehicle_common import DT


STREAMS = {'rgb': 'sensor.camera.rgb', 'semantic': 'sensor.camera.semantic_segmentation', 'depth': 'sensor.camera.depth'}
DEPTH_METERS = 1000.


def attach_views(world, ego, views, queue, actors, *, streams=STREAMS):
    calibration = {}
    library = world.get_blueprint_library()
    for name, _, mount, attributes in camera_rig(ego):
        if name not in views:
            continue
        x, y, z, yaw, pitch = mount
        placement = carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw, pitch=pitch))
        common = {key: attributes[key] for key in ('image_size_x', 'image_size_y', 'fov')}
        calibration[name] = {'mount': {'xyz_m': [x, y, z], 'yaw_deg': yaw, 'pitch_deg': pitch},
                             'attributes': common}
        for modality, kind in streams.items():
            blueprint = library.find(kind)
            for key, value in {**common, 'sensor_tick': '0'}.items():
                blueprint.set_attribute(key, value)
            if modality == 'rgb':
                for key in ('enable_postprocess_effects', 'post_process_profile', 'enable_dlss', 'use_ray_tracing'):
                    if blueprint.has_attribute(key):
                        blueprint.set_attribute(key, attributes[key])
            sensor = world.spawn_actor(blueprint, placement, attach_to=ego, attachment_type=carla.AttachmentType.Rigid)
            actors.append(sensor)
            sensor.listen(lambda data, view=name, key=modality: queue.put(((view, key), data)))
    return calibration


def nearby_lights(world, location):
    return [light for light in world.get_actors().filter('traffic.traffic_light*')
            if light.get_location().distance(location) <= 55.]


def light_records(lights):
    return [{'actor_id': light.id, 'world_xyz_m': axes(light.get_location()),
             'state': str(light.get_state())} for light in lights]


def snapshot_views(world, queue, views, lights, ego):
    expected = {(view, key) for view in views for key in STREAMS}
    packets = defaultdict(dict)
    snapshots = {}
    for _ in range(20):
        frame = world.tick()
        snapshot = world.get_snapshot()
        if snapshot.frame != frame:
            raise RuntimeError('Camera collection lost ownership of the simulator clock')
        snapshots[frame] = light_records(lights), snapshot.find(ego.id).get_transform()
        while True:
            try:
                key, data = queue.get(timeout=.10)
            except Empty:
                break
            if data.frame not in snapshots:
                continue
            packets[data.frame][key] = data
            if expected == packets[data.frame].keys():
                return data.frame, data.timestamp, packets[data.frame], *snapshots[data.frame]
    coverage = {frame: sorted(samples) for frame, samples in packets.items() if samples}
    raise RuntimeError(f'No frame contained all synchronized camera views: {coverage}')


def image_data(measurement):
    return np.frombuffer(measurement.raw_data, dtype=np.uint8).reshape(measurement.height, measurement.width, 4)


def depth_metres(bgra):
    blue, green, red = bgra[..., :3].astype(np.float32).transpose(2, 0, 1)
    return (red + green * 256 + blue * (256**2)) * (DEPTH_METERS / (256**3 - 1))


def save_frame(destination, frame, packets):
    files, semantic_counts = {}, {}
    for (view, key), measurement in packets.items():
        bgra = image_data(measurement)
        relative = f'{frame:08d}/{view}-{key}.{"npy" if key == "depth" else "png"}'
        path = destination / relative
        path.parent.mkdir(exist_ok=True)
        if key == 'depth':
            np.save(path, depth_metres(bgra), allow_pickle=False)
        elif key == 'semantic':
            classes = bgra[:, :, 2]
            ids, counts = np.unique(classes, return_counts=True)
            semantic_counts[view] = {str(int(label)): int(count) for label, count in zip(ids, counts)}
            Image.fromarray(classes).save(path)
        else:
            Image.fromarray(bgra[:, :, 2::-1]).save(path)
        files.setdefault(view, {})[key] = relative
    return files, semantic_counts


def capture(world, sites, views, samples_per_site, destination):
    original = world.get_settings()
    if original.synchronous_mode:
        raise RuntimeError('Another client already controls the simulation clock')
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.no_rendering_mode = False
    settings.tile_stream_distance = 370.
    settings.actor_active_distance = 300.
    spectator = world.get_spectator()
    old_spectator, old_weather = spectator.get_transform(), world.get_weather()
    actors, queue, observations = [], SimpleQueue(), []
    try:
        world.apply_settings(settings)
        first = pose(sites[0]['path'][0])
        spectator.set_transform(carla.Transform(first.location + carla.Location(z=17), carla.Rotation(pitch=-80)))
        wait_for_approach(world, sites[0]['path'])
        ego_model = world.get_blueprint_library().find('vehicle.sprinter.mercedes')
        ego_model.set_attribute('role_name', 'traffic_label_capture')
        ego = world.spawn_actor(ego_model, first)
        actors.append(ego)
        ego.set_simulate_physics(False)
        calibration = attach_views(world, ego, views, queue, actors)
        for site in sites:
            track = trajectory(site)
            center = np.linalg.norm(track[:, :2] - np.array(site['site_xyz_m'][:2]), axis=1).argmin()
            indices = np.linspace(max(0, center-63), min(len(track)-1, center+32), samples_per_site).round().astype(int)
            first_pose = pose(track[indices[0]])
            ego.set_transform(first_pose)
            spectator.set_transform(carla.Transform(first_pose.location + carla.Location(z=17), carla.Rotation(pitch=-80)))
            world.set_weather(getattr(carla.WeatherParameters, site['weather']))
            wait_for_approach(world, site['path'])
            for index in np.unique(indices):
                target = pose(track[index])
                ego.set_transform(target)
                world.tick()
                lights = nearby_lights(world, target.location)
                frame, timestamp, packets, states, actual = snapshot_views(world, queue, views, lights, ego)
                if max(value.timestamp for value in packets.values()) - min(value.timestamp for value in packets.values()) > 1e-6:
                    raise RuntimeError('Same-frame camera timestamps disagree')
                files, semantic_counts = save_frame(destination, frame, packets)
                fields = {'site': site['id'], 'split': site['split'], 'frame': frame, 'sim_time_s': timestamp, 'files': files,
                          'ego_xyz_m': axes(actual.location), 'ego_rpy_deg': [actual.rotation.roll,
                              actual.rotation.pitch, actual.rotation.yaw], 'traffic_lights': states,
                          'semantic_pixel_counts': semantic_counts}
                observations.append(fields)
                print(json.dumps({'site':site['id'], 'frame':frame, 'nearby_lights':len(states),
                                  'semantic_ids':{view: sorted(semantic_counts[view], key=int) for view in views}}),
                      flush=True)
        return calibration, observations
    finally:
        for actor in reversed(actors):
            if isinstance(actor, carla.Sensor) and actor.is_listening:
                actor.stop()
            actor.destroy()
        spectator.set_transform(old_spectator)
        world.set_weather(old_weather)
        world.apply_settings(original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sites-file', type=Path, required=True)
    parser.add_argument('--sites', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cameras', nargs='+', choices=CAMERAS, default=['front','rear'])
    parser.add_argument('--samples-per-site', type=int, default=6)
    args = parser.parse_args()
    if (args.output.exists() or args.samples_per_site < 1 or len(set(args.sites)) != len(args.sites)
            or len(set(args.cameras)) != len(args.cameras)):
        parser.error('Choose a new output, distinct sites and cameras, and a positive sample count')
    plan = json.loads(args.sites_file.read_text())
    by_id = {site['id']: site for site in plan['sites']}
    if any(site not in by_id for site in args.sites):
        parser.error('Choose site identifiers from the supplied plan')
    client, world = connect()
    map_hash = sha256(world.get_map().to_opendrive().encode()).hexdigest()
    if map_hash != plan['map_sha256']:
        raise ValueError('Loaded map differs from the site plan')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'.{args.output.name}-', dir=args.output.parent))
    calibration, frames = capture(world, [by_id[site] for site in args.sites], args.cameras, args.samples_per_site, work)
    write_json(work / 'manifest.json', {'schema': 'town15-traffic-supervision/v1', 'map': world.get_map().name,
        'map_sha256': map_hash, 'carla_version': client.get_server_version(), 'calibration': calibration, 'frames': frames})
    work.rename(args.output)
    print(f'Captured {len(frames)} synchronized diagnostic frames', flush=True)


if __name__ == '__main__':
    main()
