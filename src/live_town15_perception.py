"""Drive the CARLA expert while publishing synchronized model perception."""

import argparse
from base64 import b64encode
from collections import deque
from io import BytesIO
import json
from pathlib import Path
from queue import SimpleQueue
from shutil import copyfile
import signal
import time

import carla
import numpy as np
from PIL import Image
import torch
from agents.navigation.behavior_agent import BehaviorAgent
from agents.navigation.global_route_planner import GlobalRoutePlanner

from bev_policy import X_RANGE, Y_RANGE, camera_size, matches_sensor_rig
from bev_preview import write_json
from campus_route import connect, horizontal, locate, teacher_plan
from collect import attach
from export_town15_perception_viewer import projected_records
from export_town15_training_camera_viewer import CameraOverlay
from test_bev import SensorWindow
from town15_element_targets import ELEMENTS
from traffic_vectors import TrafficVectorHead
from train_joint_bev import load_model
from vehicle_common import DT, steering_geometry, wait_for_road


def camera_image(measurement):
    bgra = np.frombuffer(measurement.raw_data, dtype=np.uint8).reshape(measurement.height, measurement.width, 4)
    with BytesIO() as output:
        Image.fromarray(bgra[:, :, 2::-1]).save(output, format='JPEG', quality=93)
        return 'data:image/jpeg;base64,' + b64encode(output.getbuffer()).decode('ascii')


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    report = json.loads(args.checkpoint.with_name('report.json').read_text())
    traffic = checkpoint['traffic_vectors']
    classes = report['all_training_frames']['map']['classes']
    device = torch.device(args.device)
    model = load_model(checkpoint).to(device).eval()
    head = TrafficVectorHead.from_checkpoint(traffic['heads'][0]).to(device).eval()
    thresholds = {kind: traffic['thresholds'][kind] for kind in classes}
    if not thresholds.keys() <= head.shapes.keys():
        raise ValueError('The scored taxonomy and the trained perception head disagree')
    route = json.loads(args.route.read_text())
    config = {'model': 'TemporalBEV', 'head': type(head).__name__,
              'map_epoch': report.get('map_epoch', report['selected_epoch']), 'classes': {kind:ELEMENTS[kind].zh for kind in classes},
              'map': 'Town15', 'driver': 'BehaviorAgent', 'bev_bounds': [X_RANGE[0] - 1., X_RANGE[1] + 1.,
                                                                       Y_RANGE[0] - 1., Y_RANGE[1] + 1.]}
    args.output.mkdir(exist_ok=True)
    copyfile(Path(__file__).with_name('town15_perception_viewer.html'), args.output / 'index.html')
    write_json(args.output / 'live-config.json', config)
    write_json(args.output / 'health.json', {'state': 'starting'})

    _, world = connect()
    road = world.get_map()
    print(f'Connected to CARLA 1.0 on {road.name}', flush=True)
    original = world.get_settings()
    if original.synchronous_mode:
        raise RuntimeError('Another client already owns the Town15 simulation clock')
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.no_rendering_mode = False
    spectator = world.get_spectator()
    previous_view = spectator.get_transform()
    weather = world.get_weather()
    actors, ego = [], None
    try:
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        start = road.get_spawn_points()[route['spawn_index']]
        spectator.set_transform(carla.Transform(start.location + carla.Location(z=17), carla.Rotation(pitch=-80)))
        wait_for_road(world, start.location)
        blueprint = world.get_blueprint_library().find('vehicle.sprinter.mercedes')
        blueprint.set_attribute('role_name', 'hero')
        ego = world.spawn_actor(blueprint, start)
        ego.apply_control(carla.VehicleControl(brake=1.0))
        queue = SimpleQueue()
        rig = attach(world, ego, queue, actors)
        if not matches_sensor_rig(rig, checkpoint):
            raise RuntimeError('The CARLA LiDAR rig does not match the checkpoint')
        calibration = model.camera_parameters(rig)
        planner = GlobalRoutePlanner(road, 2.0)
        anchors = [locate(road, anchor) for anchor in route['anchors']]
        agent = BehaviorAgent(ego, behavior='cautious', opt_dict={'dt': DT}, map_inst=road, grp_inst=planner)
        agent.set_global_plan(teacher_plan(planner, [start.location, *anchors[1:]]), stop_waypoint_creation=False)
        wheelbase, max_steer = steering_geometry(ego.get_physics_control())
        vehicle = {'wheelbase_m': wheelbase, 'max_front_steer_deg': max_steer}
        sensors = SensorWindow(queue, True, route, vehicle, rig['lidar']['mount'], image_size=camera_size(checkpoint))
        print(f'CARLA 1.0 {road.name} · {route["id"]} · {device} · {len(classes)} perception classes', flush=True)
        previous_pose = start.location
        attitudes = {}
        update_times = deque(maxlen=30)
        wheels = carla.VehicleWheelLocation
        last_capture = time.monotonic()
        distance = 0.
        while True:
            tick_started = time.monotonic()
            world.tick()
            snapshot = world.get_snapshot()
            state = snapshot.find(ego.id)
            pose = state.get_transform()
            frame = snapshot.frame
            attitudes[frame] = pose.rotation
            attitudes.pop(frame - 60, None)
            distance += horizontal(previous_pose, pose.location)
            previous_pose = pose.location
            sensors.vehicle_by_frame[frame] = {'timestamp':snapshot.timestamp.elapsed_seconds,
                                               'speed_mps':state.get_velocity().length(),
                                               'steer_left_deg':ego.get_wheel_steer_angle(wheels.FL_Wheel),
                                               'steer_right_deg':ego.get_wheel_steer_angle(wheels.FR_Wheel),
                                               'distance_m':distance}
            reading = sensors.read(frame)
            if reading is not None:
                row, inputs = reading
                begin = time.perf_counter()
                rgb, lidar, odometry = (item.to(device) for item in inputs[:3])
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    shared, detail = model.encode_bev(rgb, lidar, odometry, return_detail=True,
                                                      use_odometry_prior=checkpoint.get('use_odometry_prior', False),
                                                      camera_calibration=calibration)
                    raw = head(detail, shared)
                predictions = head.decode({kind:raw[kind].float() for kind in thresholds}, thresholds)[0]
                inference_ms = 1000 * (time.perf_counter() - begin)
                image = sensors.matched_front
                attitude = attitudes[sensors.last_frame]
                overlay = CameraOverlay(sensors.matched_cloud, rig, pitch_deg=attitude.pitch, roll_deg=attitude.roll)
                size = [image.width, image.height]
                vectors = [item for item, _ in projected_records(predictions, overlay, size)]
                update_times.append(time.monotonic())
                wall_hz = ((len(update_times) - 1) / (update_times[-1] - update_times[0]) if len(update_times) > 1 else 0.)
                record = {'frame': sensors.last_frame, 'camera_frame': image.frame, 'sim_time_s':row['sim_time_s'],
                          'route':route['id'], 'speed_kmh':row['vehicle']['speed_mps'] * 3.6,
                          'distance_m':row['vehicle']['distance_m'], 'inference_ms':inference_ms, 'wall_hz':wall_hz,
                          'image':camera_image(image), 'size':size, 'road_elements':vectors, 'reference':[]}
                write_json(args.output / 'latest.json', record)
                if len(update_times) == 1:
                    write_json(args.output / 'health.json', {'state': 'running'})
                    print(f'First synchronized camera/BEV observation at frame {image.frame}', flush=True)
                last_capture = update_times[-1]
            if time.monotonic() - last_capture > 20:
                raise RuntimeError('No synchronized camera and LiDAR frames received for 20 s')
            ego.apply_control(agent.run_step())
            time.sleep(max(0., DT - (time.monotonic() - tick_started)))
    finally:
        for actor in reversed(actors):
            actor.stop()
            actor.destroy()
        if ego is not None:
            ego.destroy()
        spectator.set_transform(previous_view)
        world.set_weather(weather)
        world.apply_settings(original)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'route', 'output'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    try:
        run(args)
    except KeyboardInterrupt:
        write_json(args.output / 'health.json', {'state': 'stopped'})
    except Exception as error:
        if args.output.joinpath('live-config.json').is_file():
            write_json(args.output / 'health.json', {'state': 'error', 'message':str(error)})
        raise
