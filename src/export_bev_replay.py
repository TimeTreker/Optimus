"""Replay TemporalBEV on recorded sensors with an optional OpenDRIVE comparison."""

import argparse
from base64 import b64encode
from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from bev_policy import BEV_SIZE, X_RANGE, Y_RANGE, TemporalBEV, camera_size, matches_sensor_rig
from bev_topology import decode_topology
from bev_vector_recordings import VectorRecordings, temporal_inputs
from bev_vector_targets import OpenDriveVectors, feature_records
from export_road_context import RoadContext, predicted_boundary, simplify
from project_road_camera import recorded_planar_pose
from semantic_vectors import select_vectors, unpack_predictions
from stop_line_filter import StopLineFilter, TIME_EPSILON_S
from traffic_vector_targets import TrafficTargets
from traffic_vectors import RecordedTrafficVectors


def map_reference(context, rows, index):
    position, yaw = recorded_planar_pose(context.map, rows, index)
    view = context.snapshot(position, yaw, X_RANGE, Y_RANGE)
    objects = [{'id': mark['id'], 'kind': mark['kind'], 'points': mark['points']}
               for mark in view['traffic_objects'] if mark['kind'] in {'stop_line', 'crosswalk'}]
    seen = set()
    for mark in view['lane_markings']:
        style = mark['style']
        points = np.round(simplify(np.asarray(mark['points']), .04), 2).tolist()
        path = tuple(map(tuple, points))
        # Opposite lane records can describe the same painted boundary.
        key = (style, min(path, path[::-1]))
        if key not in seen:
            objects.append({'kind': 'lane_marking', 'style': style, 'points': points})
            seen.add(key)
    return {'road_boundaries_m': view['road_edges'], 'markings': objects}


def model_vectors(probability, thresholds):
    topology = decode_topology(probability, thresholds, X_RANGE, Y_RANGE)
    boundary = predicted_boundary({'topology': topology, 'x_m': X_RANGE, 'y_m': Y_RANGE})
    return {'road_boundaries_m': boundary['lines'],
            'nodes_m': [node[:2] for node in topology['nodes_xy_confidence']],
            'edges': [edge[:2] for edge in topology['edges']],
            'road_probability_u8': b64encode(bytes(topology['road_probability'])).decode('ascii')}


def export(args):
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    topology = checkpoint.get('topology')
    vector_config = checkpoint.get('semantic_vectors')
    traffic_config = checkpoint.get('traffic_vectors')
    if topology is None and vector_config is None:
        raise ValueError('A TemporalBEV checkpoint with a topology head is required')
    thresholds = vector_config['thresholds'] if vector_config else None
    stop_filter = None
    stop_filter_info = None
    if getattr(args, 'stop_filter_config', None) is not None:
        profile = json.loads(args.stop_filter_config.read_text())
        if (profile['schema'] != 'town15-stop-line-confirmation/v1' or vector_config is None
                or profile['checkpoint_sha256'] != sha256(args.checkpoint.read_bytes()).hexdigest()):
            raise ValueError('The stop-line confirmation profile requires its calibrated checkpoint')
        mode = getattr(args, 'stop_filter_mode', None) or profile['default_mode']
        settings = profile['modes'][mode]
        if mode == 'temporal':
            stop_filter = StopLineFilter(**settings)
        else:
            thresholds = {**thresholds, 'stop_line': settings['min_score']}
        stop_filter_info = {'mode': mode, 'settings': settings}
    traffic = RecordedTrafficVectors(traffic_config, checkpoint['calibration']) if traffic_config else None
    model = TemporalBEV(checkpoint['calibration'], checkpoint['use_camera'],
                        structured=checkpoint.get('structured', False), topology=topology is not None,
                        semantic_vectors=vector_config is not None,
                        semantic_ground_detail=bool(vector_config and vector_config.get('ground_detail')),
                        image_encoder=checkpoint.get('image_encoder'), camera_lift=checkpoint.get('camera_lift'),
                        temporal_fusion=checkpoint.get('temporal_fusion'),
                        calibration_hint=checkpoint.get('calibration_hint',False),
                        high_res_detail=checkpoint.get('high_res_detail',False),
                        scene_conditioned_speed=checkpoint.get('scene_conditioned_speed', False))
    missing, unexpected = model.load_state_dict(checkpoint['state_dict'], strict=vector_config is None)
    if unexpected or any(not key.startswith('vector_head.') for key in missing):
        raise ValueError('Mismatched TemporalBEV checkpoint')
    if vector_config is not None:
        model.vector_head.load_state_dict(vector_config['state_dict'])
    model.eval()
    dataset = VectorRecordings([args.recording], checkpoint['use_camera'], camera_size(checkpoint))
    if len(dataset.episodes) != 1 or not matches_sensor_rig(dataset.calibration, checkpoint):
        raise ValueError('Recording must be complete and match the model sensor rig')
    camera_calibration = model.camera_parameters(dataset.calibration)
    episode = dataset.episodes[0]
    rows, times = episode['rows'], episode['time']
    anchor = next((i for i, row in enumerate(rows) if row['frame'] == args.frame), None)
    if anchor is None:
        raise ValueError(f'Frame {args.frame} is absent from {args.recording}')
    timestamp = times[anchor]
    indices = [index for index, time in enumerate(times)
               if timestamp - args.before <= time <= timestamp + args.after and (index - anchor) % args.stride == 0]
    emitted = set(indices)
    if stop_filter:
        # Confirmation consumes the sensor cadence, independent of the viewer's replay stride.
        first = bisect_left(times, times[indices[0]] - stop_filter.history_s - TIME_EPSILON_S)
        indices = range(first, indices[-1] + 1)
    context = RoadContext(args.map.read_text()) if args.map is not None else None
    traffic_reference = TrafficTargets(context) if traffic and context else None
    reference = (traffic_reference.road if traffic_reference else OpenDriveVectors(context, (X_RANGE, Y_RANGE))
                 ) if context and vector_config else None
    frames = []
    start = times[min(emitted)]
    with torch.inference_mode():
        for first in range(0,len(indices),16):
            batch = indices[first:first+16]
            rgb,lidar,motion=temporal_inputs(episode,batch)
            bev, detail = model.encode_bev(rgb, lidar, motion, return_detail=True,
                                           camera_calibration=camera_calibration)
            raster = model.topology_head(bev).sigmoid().numpy() if topology is not None else [None] * len(bev)
            proposed = (unpack_predictions(model.vector_head(model.vector_features(bev,rgb,lidar)), model.vector_head.anchors.numpy(),
                                           min(thresholds.values()))
                        if vector_config else [None] * len(bev))
            supplemental = traffic.predict(args.recording, rows, batch, bev, detail=detail) if traffic else [None] * len(batch)
            for index, probability, detections, extra in zip(batch, raster, proposed, supplemental):
                if vector_config:
                    features = select_vectors(detections, thresholds)
                    if traffic:
                        features = traffic.merge(features, extra)
                    if stop_filter:
                        features = stop_filter.update(times[index], rows[index]['odom'], features)
                if index not in emitted:
                    continue
                frame = {'frame': rows[index]['frame'], 'seconds': round(times[index] - start, 3)}
                if vector_config:
                    frame['model'] = {'features': features}
                    if probability is not None:
                        pixels = np.rint(probability[0] * 255).astype(np.uint8)
                        frame['model']['road_probability_u8'] = b64encode(pixels.tobytes()).decode('ascii')
                    if reference:
                        core = reference.features(rows, index)
                        labels = feature_records(core)
                        if traffic_reference:
                            labels.extend(traffic_reference.supplemental_records(rows, index, core))
                        frame['reference'] = {'features': labels}
                else:
                    frame['model'] = model_vectors(probability, topology['thresholds'])
                    if context:
                        frame['reference'] = map_reference(context, rows, index)
                frames.append(frame)
    manifest = json.loads((args.recording / 'manifest.json').read_text())
    return {'schema': ('temporalbev-semantic-vector-replay/v1' if vector_config else 'temporalbev-vector-replay/v1'),
            'route': manifest['route']['id'],
            'sample_hz': manifest['sample_hz'], 'comparison_frame': args.frame,
            'checkpoint_topology_epoch': topology['epoch'] if topology else None,
            'checkpoint_semantic_vector_epoch': vector_config['epoch'] if vector_config else None,
            **({'checkpoint_traffic_vector_epoch': traffic_config['epoch'],
                'traffic_vector_kinds': list(traffic_config['thresholds'])} if traffic else {}),
            'semantic_vector_training_routes': vector_config['trained_routes'] if vector_config else None,
            'encoder_training_routes': checkpoint['trained_routes'],
            **{key:checkpoint[key] for key in ('camera_lift','temporal_fusion') if key in checkpoint},
            'x_range_m': X_RANGE, 'y_range_m': Y_RANGE,
            'vehicle_m': manifest['vehicle']['dimensions_m'][:2], 'size': BEV_SIZE,
            'topology_thresholds': dict(zip(('road', 'node', 'edge'), topology['thresholds'])) if topology else None,
            'map_sha256': context.map_sha256 if context else None,
            **({'stop_line_filter': stop_filter_info} if stop_filter_info else {}),
            'frames': frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, help='OpenDRIVE map for an optional separate reference layer')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frame', type=int, required=True)
    parser.add_argument('--before', type=float, default=3.0)
    parser.add_argument('--after', type=float, default=7.0)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--stop-filter-config', type=Path, help='Optional checkpoint-specific stop-line confirmation profile')
    parser.add_argument('--stop-filter-mode', choices=('confidence', 'temporal'),
                        help='Override the profile default for this replay')
    args = parser.parse_args()
    if min(args.before, args.after) < 0 or args.stride < 1 or args.output.exists():
        parser.error('Choose nonnegative timing, positive stride and a new output file')
    if args.stop_filter_mode and not args.stop_filter_config:
        parser.error('--stop-filter-mode requires --stop-filter-config')
    replay = export(args)
    with args.output.open('x') as output:
        json.dump(replay, output, separators=(',', ':'), allow_nan=False)
    print(f"Exported {len(replay['frames'])} synchronized BEV frames from {replay['route']}")


if __name__ == '__main__':
    main()
