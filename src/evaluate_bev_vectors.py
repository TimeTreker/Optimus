"""Compare trained vector heads on frozen, geographically held-out Town15 sites."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from shapely.geometry import LineString

from bev_policy import TemporalBEV, X_RANGE, Y_RANGE, camera_size, matches_sensor_rig
from bev_vector_recordings import VectorRecordings, temporal_inputs
from bev_vector_targets import OpenDriveVectors, feature_records
from camera_calibration_hint import NOISE_LIMITS, biased_camera_parameters
from collect_semantic_sites import historical_tracks
from export_road_context import RoadContext
from learned_camera_lift import camera_image_drift
from semantic_vectors import KINDS, select_vectors, unpack_predictions
from traffic_vector_targets import TrafficTargets
from traffic_vectors import RecordedTrafficVectors, SHAPES
from train_bev_vectors import MATCH_M, metrics


ALL_KINDS = (*KINDS, *(kind for kind in SHAPES if kind not in KINDS))
ODOMETRY_BIAS = (1.2, -.8, .1)


def split_coverage(root, catalog, road, legacy):
    groups = {split:[] for split in ('train','validation','test')}
    for site in catalog['sites']:
        directory = root/site['split']/site['id']
        info = json.loads((directory/'manifest.json').read_text())
        if info['site'] != site or info['map_sha256'] != catalog['map_sha256']:
            raise ValueError(f'Recording differs from the frozen plan: {directory}')
        with (directory/'samples.jsonl').open() as source:
            track = LineString([json.loads(line)['label_pose']['xyz_m'][:2] for line in source])
        groups[site['split']].append((directory,track,info['samples']))
    distances = {}
    for a,b in (('train','validation'),('train','test'),('validation','test')):
        distances[f'{a}/{b}'] = min(first[1].distance(second[1]) for first in groups[a] for second in groups[b])
    if legacy:
        history = historical_tracks(road,legacy)
        for split in ('validation','test'):
            distances[f'legacy/{split}'] = min(group[1].distance(history) for group in groups[split])
    # Camera poses are spaced inside, rather than exactly at, the design endpoints.
    if min(distances.values()) < catalog['split_separation_m'] - .5:
        raise ValueError(f'Geographic split leakage: {distances}')
    return groups, {name:round(distance,2) for name,distance in distances.items()}


@torch.inference_mode()
def evaluate(path, dataset, selections, truth, split, kinds=KINDS, tight_match_m=None, *,
             camera_drift=0., odometry='default', device='cpu', batch_size=24, cpu_bf16=False,
             calibration_mode='nominal'):
    checkpoint = torch.load(path,weights_only=True,map_location='cpu')
    vector = checkpoint['semantic_vectors']
    traffic_config = checkpoint.get('traffic_vectors')
    evaluation_routes = {row['route'] for row in dataset.routes}
    fields = ('trained_routes', 'initial_head_routes', 'validation_routes') if split == 'test' else (
        'trained_routes', 'initial_head_routes')
    for config in (checkpoint, vector, traffic_config or {}):
        for name in fields:
            if evaluation_routes.intersection(config.get(name, [])):
                raise ValueError(f'{path} already used a {split} episode for {name}')
    if not matches_sensor_rig(dataset.calibration, checkpoint):
        raise ValueError('Test rig differs from the model sensor rig')
    if odometry == 'absent' and not checkpoint.get('temporal_fusion'):
        raise ValueError('Only learned temporal fusion supports missing odometry')
    if dataset.image_size != camera_size(checkpoint):
        raise ValueError('Test camera resolution differs from the checkpoint encoder')
    model = TemporalBEV(checkpoint['calibration'],checkpoint['use_camera'],structured=checkpoint.get('structured',False),
                        topology=checkpoint.get('topology') is not None,semantic_vectors=True,
                        semantic_ground_detail=vector.get('ground_detail',False),
                        image_encoder=checkpoint.get('image_encoder'), camera_lift=checkpoint.get('camera_lift'),
                        temporal_fusion=checkpoint.get('temporal_fusion'),
                        calibration_hint=checkpoint.get('calibration_hint',False),
                        high_res_detail=checkpoint.get('high_res_detail',False))
    missing, unexpected = model.load_state_dict(checkpoint['state_dict'],strict=False)
    if unexpected or any(not key.startswith('vector_head.') for key in missing):
        raise ValueError('Mismatched driving and vector checkpoints')
    model.vector_head.load_state_dict(vector['state_dict'])
    if cpu_bf16 and model.image_encoder_config:
        model.image.cpu_bf16 = True
    model.to(device).eval()
    nominal_camera = model.camera_parameters(dataset.calibration)
    camera_calibration = nominal_camera
    calibration_diagnostic = None
    random_calibration_diagnostic = None
    if calibration_mode == 'missing':
        camera_calibration = None
    elif calibration_mode == 'biased':
        if nominal_camera is None:
            raise ValueError('Camera calibration stress requires a calibration-hint checkpoint')
        camera_calibration = biased_camera_parameters(nominal_camera)
        errors = torch.zeros((2,len(NOISE_LIMITS)),device=device)
        random_errors = torch.zeros_like(errors)
        noise_scale = nominal_camera.new_tensor(NOISE_LIMITS)
        random_generator = torch.Generator(device=device).manual_seed(20261209)
        random_draws = 4
        label_valid = nominal_camera.isfinite().all(dim=-1)
        corrections = 0

        def observe_correction(module, inputs, _output):
            nonlocal corrections
            appearance, provided = inputs
            adjusted, _ = module.adjusted(appearance, provided)
            observed = provided[:, label_valid]
            nominal = nominal_camera[label_valid]
            errors[0].add_((observed - nominal).abs().sum(dim=(0,1)))
            errors[1].add_((adjusted[:, label_valid] - nominal).abs().sum(dim=(0,1)))
            corrections += len(adjusted) * len(nominal)
            for _ in range(random_draws):
                draw = torch.rand(provided.shape, device=device, generator=random_generator)
                synthetic = nominal_camera + (2 * draw - 1) * noise_scale
                recovered, _ = module.adjusted(appearance, synthetic)
                random_errors[0].add_((synthetic[:, label_valid] - nominal).abs().sum(dim=(0,1)))
                random_errors[1].add_((recovered[:, label_valid] - nominal).abs().sum(dim=(0,1)))

        correction_hook = model.camera_lift.calibration_hint.register_forward_hook(observe_correction)
    anchors = model.vector_head.anchors.cpu().numpy()
    traffic = RecordedTrafficVectors(traffic_config, checkpoint['calibration']) if traffic_config else None
    proposed, site_metrics = [], {}
    thresholds = vector['thresholds']
    active = {**thresholds, **(traffic.thresholds if traffic else {})}
    scoring = {kind: active.get(kind, 1.01) for kind in kinds}
    for route,episode,indices,references in zip(dataset.routes,dataset.episodes,selections,truth):
        detections=[]
        for first in range(0,len(indices),batch_size):
            batch = indices[first:first+batch_size]
            rgb, lidar, motion = (value.to(device) for value in temporal_inputs(episode,batch))
            rgb = camera_image_drift(rgb, camera_drift)
            if odometry == 'absent':
                motion = None
            elif odometry == 'biased':
                motion = motion + motion.new_tensor(ODOMETRY_BIAS)
            bev, detail = model.encode_bev(rgb, lidar, motion, return_detail=True,
                                           use_odometry_prior=odometry in ('recorded', 'biased'),
                                           camera_calibration=camera_calibration)
            output = model.vector_head(model.vector_features(bev, rgb, lidar))
            core = [select_vectors(items,thresholds) for items in
                    unpack_predictions(output,anchors,min(thresholds.values()))]
            if traffic:
                extra = traffic.predict(Path(route['path']), episode['rows'], batch, bev.cpu(),
                                        detail=detail.cpu() if detail is not None else None, camera_drift=camera_drift,
                                        odometry_bias=ODOMETRY_BIAS if odometry == 'biased' else None)
                core = [traffic.merge(features, elements) for features, elements in zip(core, extra)]
            detections.extend(core)
        site_metrics[route['route']], _ = metrics(detections,references,scoring,kinds=kinds)
        proposed.extend(detections)
    flat_truth = [item for episode in truth for item in episode]
    overall, _ = metrics(proposed,flat_truth,scoring,kinds=kinds)
    tight = (metrics(proposed,flat_truth,scoring,kinds=kinds,match_m=tight_match_m)[0]
             if tight_match_m is not None else None)
    if calibration_mode == 'biased':
        correction_hook.remove()
        raw, adjusted = (errors / max(1, corrections)).cpu().tolist()
        parameters = ['x_m','y_m','z_m','yaw_rad','pitch_rad','roll_rad','fov_rad',
                      'cx_normalized','cy_normalized']
        calibration_diagnostic = {'parameters':parameters,
                                  'camera_frames':corrections,'raw_mean_abs':raw,'adjusted_mean_abs':adjusted}
        raw, adjusted = (random_errors / max(1, corrections * random_draws)).cpu().tolist()
        random_calibration_diagnostic = {'parameters':parameters,'draws_per_camera_frame':random_draws,
                                         'camera_draws':corrections*random_draws,'raw_mean_abs':raw,
                                         'adjusted_mean_abs':adjusted}
    print(path.parent.name, split, odometry, camera_drift, calibration_mode,
          {kind:round(result['f1'],3) for kind,result in overall.items()},flush=True)
    odometry_source = ('sensors_only' if odometry == 'absent' or
                       (odometry == 'default' and checkpoint.get('temporal_fusion')) else 'proposal')
    return {'checkpoint':str(path),'epoch':vector['epoch'],'thresholds':active,'overall':overall,
            'temporal_odometry':odometry_source if checkpoint.get('temporal_fusion') else 'fixed_alignment',
            **({'calibration_mode':calibration_mode} if model.calibration_hint_config else {}),
            **({'synthetic_calibration_error':calibration_diagnostic} if calibration_diagnostic else {}),
            **({'random_synthetic_calibration_error':random_calibration_diagnostic}
               if random_calibration_diagnostic else {}),
            **({'traffic_epoch':traffic_config['epoch']} if traffic_config else {}),
            'sites':site_metrics, **({'tight_match':{'distance_m':tight_match_m,'overall':tight}} if tight else {})}


def references(dataset, selections, context, include_traffic):
    traffic = TrafficTargets(context) if include_traffic else None
    target = traffic.road if traffic else OpenDriveVectors(context,(X_RANGE,Y_RANGE))
    result = []
    for episode, indices in zip(dataset.episodes, selections):
        rows = episode['rows']
        episode_refs = []
        for index in indices:
            core = target.features(rows, index)
            records = feature_records(core)
            if traffic:
                records.extend(traffic.supplemental_records(rows,index,core))
            episode_refs.append(records)
        result.append(episode_refs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection',type=Path,required=True)
    parser.add_argument('--map',type=Path,required=True)
    parser.add_argument('--legacy',type=Path,nargs='*',default=[])
    parser.add_argument('--checkpoints',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stride',type=int,default=3)
    parser.add_argument('--threads',type=int,default=6)
    parser.add_argument('--traffic-elements',action='store_true',help='Score additional painted and elevated traffic elements')
    parser.add_argument('--tight-match-m',type=float,help='Also report a stricter metric on identical vectors and thresholds')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--cpu-bf16',action='store_true',help='Use BF16 for DINOv3 on compatible CPUs')
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--camera-drift',type=float,default=0.,help='Repeat with a fixed shift and roll in each camera')
    parser.add_argument('--odometry-stress',action='store_true',
                        help='Repeat with biased odometry and compare the optional recorded proposal when supported')
    parser.add_argument('--calibration-stress',action='store_true',
                        help='Repeat with biased and missing camera metadata for calibration-hint checkpoints')
    args=parser.parse_args()
    if min(args.threads,args.stride,args.batch_size)<1 or args.camera_drift<0 or args.output.exists():
        parser.error('Use positive evaluation settings and a new output file')
    if args.cpu_bf16 and args.device!='cpu':
        parser.error('--cpu-bf16 requires --device cpu')
    if args.tight_match_m is not None and not 0 < args.tight_match_m < MATCH_M:
        parser.error(f'The stricter match distance must be between 0 and {MATCH_M} m')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    context = RoadContext(args.map.read_text())
    catalog = json.loads((args.collection/'sites.json').read_text())
    if catalog['map_sha256'] != context.map_sha256:
        raise ValueError('OpenDRIVE differs from the collection plan')
    groups, distance = split_coverage(args.collection,catalog,context.map,args.legacy)
    kinds = ALL_KINDS if args.traffic_elements else KINDS
    dataset, truth, results, drift, odometry_stress, calibration_stress = None, None, [], [], [], []
    for path in args.checkpoints:
        checkpoint = torch.load(path, weights_only=True, map_location='cpu')
        size = camera_size(checkpoint)
        optional_odometry = bool(checkpoint.get('temporal_fusion'))
        optional_calibration = bool(checkpoint.get('calibration_hint'))
        del checkpoint
        if dataset is None or dataset.image_size != size:
            dataset = VectorRecordings([row[0] for row in groups['test']],True,size)
            selections = [np.arange(0,len(episode['rows']),args.stride) for episode in dataset.episodes]
        if truth is None:
            truth = references(dataset,selections,context,args.traffic_elements)
        inputs = path, dataset, selections, truth, 'test', kinds, args.tight_match_m
        runtime = {'device':args.device, 'batch_size':args.batch_size, 'cpu_bf16':args.cpu_bf16}
        results.append(evaluate(*inputs, **runtime))
        if args.camera_drift:
            drift.append(evaluate(*inputs, camera_drift=args.camera_drift, **runtime))
        if args.odometry_stress:
            modes = ('recorded','biased') if optional_odometry else ('biased',)
            odometry_stress.extend({'mode':mode, **evaluate(*inputs, odometry=mode, **runtime)} for mode in modes)
        if args.calibration_stress and optional_calibration:
            calibration_stress.extend(evaluate(*inputs, calibration_mode=mode, **runtime)
                                      for mode in ('biased','missing'))
    report = {'schema':'town15-semantic-test/v1','map_sha256':context.map_sha256,
              'device':args.device,'cpu_bf16':args.cpu_bf16,
              'min_geographic_separation_m':distance,'stride':args.stride,'match_distance_m':MATCH_M,
              'capture_splits':{name:{'sites':len(group),'frames':sum(item[2] for item in group)}
                                for name,group in groups.items()},
              'evaluated_frames':sum(map(len,selections)),'results':results}
    if drift:
        report['camera_drift'] = {'strength':args.camera_drift, 'results':drift}
    if odometry_stress:
        report['odometry_stress'] = {'bias_xy_yaw':ODOMETRY_BIAS, 'results':odometry_stress}
    if calibration_stress:
        report['calibration_stress'] = {'results':calibration_stress}
    with args.output.open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
