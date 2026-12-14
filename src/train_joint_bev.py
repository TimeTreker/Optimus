"""Fine-tune a shared TemporalBEV, its driving decoder, and continuous map heads."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

from bev_policy import BEV_SIZE, TemporalBEV, X_RANGE, Y_RANGE, camera_size, matches_sensor_rig
from bev_vector_recordings import VectorRecordings, temporal_inputs
from bev_vector_targets import encode_labels, feature_records
from camera_calibration_hint import NOISE_LIMITS, reflect_camera_parameters, training_camera_parameters
from camera_depth_supervision import CameraDepthHead, depth_recordings
from evaluate_bev_vectors import ALL_KINDS
from export_road_context import RoadContext
from learned_camera_lift import RAW_IMAGE_SIZE, camera_image_drift
from learned_temporal_fusion import perturb_odometry
from semantic_vectors import KINDS, select_vectors, unpack_predictions, vector_loss
from traffic_vector_targets import TrafficTargets
from traffic_vectors import SHAPES, TrafficProjection, TrafficVectorHead, targets_for, traffic_loss, vector_record
from train_bev import Demonstrations, evaluate, loss_fn, mirror_examples
from train_bev_vectors import MATCH_M, MIRRORED_STYLE, metrics
from train_traffic_vectors import SCORE_CUTS as TRAFFIC_CUTS


BOUNDS = (X_RANGE, Y_RANGE)
RARE_CLASSES = ('traffic_light', 'speed_marking', 'stop_marking')
SCREEN_MIN_PRECISION = .70
SCREEN_MIN_RECALL = .65


def vectors_for(core, extras):
    return feature_records(core) + [vector_record(kind, points.tolist()) for kind, points in extras
                                   if kind not in KINDS]


def raster_targets(core, objects):
    shapes = [(kind, points, 1 if kind=='crosswalk' else 0) for kind, _, points in core]
    shapes.extend((kind, points, int(len(points)>2)) for kind, points in objects if kind not in KINDS)
    lower = np.array([X_RANGE[0],Y_RANGE[0]])
    step = (np.array([X_RANGE[1],Y_RANGE[1]])-lower)/BEV_SIZE
    images = {kind:Image.new('L',(BEV_SIZE,BEV_SIZE)) for kind in ALL_KINDS}
    for kind, points, polygon in shapes:
        pixels = [(float(y),float(x)) for x,y in (points-lower)/step-.5]
        draw = ImageDraw.Draw(images[kind])
        if polygon:
            draw.polygon(pixels,fill=1)
        elif len(pixels)==1:
            x,y=pixels[0]
            draw.ellipse((x-.65,y-.65,x+.65,y+.65),fill=1)
        else:
            draw.line(pixels,fill=1,width=1)
    return np.stack([np.asarray(image) for image in images.values()])


def raster_loss(logits, truth):
    target = truth.bool()
    confidence = logits.sigmoid()
    pos = (F.softplus(-logits) * (1-confidence).square() * target).sum((0,2,3))
    neg = (F.softplus(logits) * confidence.square() * ~target).sum((0,2,3))
    return (pos/target.sum((0,2,3)).clamp_min(1) + neg/(~target).sum((0,2,3)).clamp_min(1)).mean()


@torch.no_grad()
def prepare_map(dataset, target, projection, centers, stride, mirror=False, raster=False,
                calibration_mirror=False):
    inputs, references, rare_validation = [], [], []
    for route, episode in zip(dataset.routes, dataset.episodes):
        counts = Counter()
        indices = np.arange(0, len(episode['rows']), stride)
        rows = episode['rows']
        for start in range(0, len(indices), 16):
            group = indices[start:start+16]
            rgb, lidar, motion = temporal_inputs(episode, group)
            native = (projection.recorded_features(Path(route['path']),rows,group,True).half().cpu()
                      if projection is not None else torch.empty((len(group),0)))
            core = [target.road.features(rows, i) for i in group]
            traffic = [target.features(rows, i, c) for i, c in zip(group, core)]
            def add(camera, scan, delta, projected, lines, objects, mirrored=False):
                old = [encode_labels(frame, BOUNDS) for frame in lines]
                new = [targets_for(frame, centers) for frame in objects]
                encoded = tuple(torch.from_numpy(np.stack(values)) for values in zip(*old, strict=True))
                dense = tuple(torch.from_numpy(np.stack(values)) for values in zip(*new, strict=True))
                row = (camera, scan, delta, projected, *encoded, *dense)
                if raster:
                    occupancy = np.stack([raster_targets(a,b) for a,b in zip(lines,objects,strict=True)])
                    row = (*row,torch.from_numpy(occupancy))
                if calibration_mirror:
                    row = (*row, torch.full((len(camera),), mirrored, dtype=torch.bool))
                inputs.append(row)
            add(rgb,lidar,motion,native,core,traffic)
            if mirror:
                flipped_motion = motion.clone()
                flipped_motion[:, 1:] *= -1
                flipped_core = [[(k,MIRRORED_STYLE.get(s,s),p*[1,-1]) for k,s,p in frame] for frame in core]
                flipped_traffic = [[(k,p*[1,-1]) for k,p in frame] for frame in traffic]
                add(rgb[:,:,[0,2,1,3]].flip(-1),lidar.flip(-1),flipped_motion,native.flip(-1),
                    flipped_core,flipped_traffic,mirrored=True)
            for lines, objects in zip(core, traffic):
                records = vectors_for(lines, objects)
                references.append(records)
                counts.update(item['kind'] for item in records)
                rare_validation.append(bool(route['site'] and route['site']['split'] == 'train'))
        print(json.dumps({'route': route['route'], 'frames':len(indices),'labels':dict(counts),
                          'reflected_examples':mirror}), flush=True)
    return TensorDataset(*(torch.cat(group) for group in zip(*inputs, strict=True))), references, rare_validation


def unpack_validation(predictions, refs, is_extra, kinds, minimum):
    score = {}
    cuts = {}
    for rare in (False, True):
        classes = tuple(kind for kind in kinds if (kind in RARE_CLASSES)==rare)
        usable = [index for index, marked in enumerate(is_extra) if rare or not marked]
        if classes:
            actual, thresholds = metrics([predictions[i] for i in usable],[refs[i] for i in usable],
                                           kinds=classes,score_cuts=minimum)
            score.update(actual)
            cuts.update(thresholds)
    return score, cuts


@torch.no_grad()
def assess_map(model, head, loader, refs, extra, included, device, *, camera_only=False,
               camera_calibration=None):
    model.eval()
    head.eval()
    core, traffic = [], []
    anchors = model.vector_head.anchors.detach().cpu().numpy()
    core_cuts = (.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.8,.9)
    for rgb,lidar,motion,native,*_ in loader:
        rgb,lidar,motion,native = (value.to(device,non_blocking=True) for value in (rgb,lidar,motion,native))
        if camera_only:
            lidar = torch.zeros_like(lidar)
        bev,detail = model.encode_bev(rgb,lidar,motion,return_detail=True,camera_calibration=camera_calibration)
        raw = model.vector_head(model.vector_features(bev,rgb,lidar))
        core.extend(select_vectors(x,dict.fromkeys(KINDS,min(core_cuts)))
                    for x in unpack_predictions(raw,anchors,min(core_cuts)))
        traffic.extend(head.decode(head(detail if detail is not None else native.float(),bev),
                                   dict.fromkeys(included,min(TRAFFIC_CUTS))))
    c, ct = unpack_validation(core,refs,extra,KINDS,core_cuts)
    t, tt = unpack_validation(traffic,refs,extra,included,TRAFFIC_CUTS)
    active = {kind:tt[kind] for kind, stat in t.items()
              if stat['targets'] and (kind not in c or stat['f1'] > c[kind]['f1'])}
    return {**c, **{kind:t[kind] for kind in active}}, ct, active, {'core':c,'traffic':t}


def drop_lidar(lidar, rate):
    if rate == 1.:
        return torch.zeros_like(lidar), len(lidar)
    if not rate:
        return lidar, 0
    # Keep the current and historical scans together when dropping a sample.
    dropped = torch.rand(len(lidar), device=lidar.device) < rate
    mask = dropped.view(-1, *([1] * (lidar.ndim - 1)))
    return lidar.masked_fill(mask, 0.), int(dropped.sum())


def driver_stable(now, baseline):
    return (now['trajectory_mean_error_m'] <= baseline['trajectory_mean_error_m'] + .08
            and now['loss'] <= baseline['loss'] * 1.06
            and now['braking_recall_at_0_2'] >= baseline['braking_recall_at_0_2'] - .035)


def supports_planning(scores):
    return all(kind in scores and scores[kind]['targets']
               and scores[kind]['precision']>=SCREEN_MIN_PRECISION
               and scores[kind]['recall']>=SCREEN_MIN_RECALL for kind in ALL_KINDS)


def load_model(base, replacement_encoder=None, replacement_lift=False, replacement_temporal=False,
               add_calibration_hint=False, add_high_res_detail=False):
    vector = base['semantic_vectors']
    model = TemporalBEV(base['calibration'], base['use_camera'], structured=base.get('structured', False),
                        topology=base.get('topology') is not None, semantic_vectors=True,
                        semantic_ground_detail=vector.get('ground_detail', False),
                        image_encoder=replacement_encoder or base.get('image_encoder'),
                        camera_lift='learned' if replacement_lift else base.get('camera_lift'),
                        temporal_fusion=('learned_odom_proposal' if replacement_temporal
                                         else base.get('temporal_fusion')),
                        calibration_hint=add_calibration_hint or base.get('calibration_hint', False),
                        high_res_detail=add_high_res_detail or base.get('high_res_detail', False),
                        scene_conditioned_speed=base.get('scene_conditioned_speed', False))
    allowed = ('vector_head.', 'image.') if replacement_encoder else ('vector_head.',)
    state = base['state_dict']
    if replacement_encoder:
        state = {key: value for key, value in state.items() if not key.startswith('image.')}
    if replacement_lift:
        allowed = (*allowed,'camera_lift.')
        state = {key:value for key,value in state.items() if key not in ('projection','visibility')}
    if replacement_temporal:
        allowed = (*allowed, 'history_match.')
    if add_calibration_hint:
        allowed = (*allowed, 'camera_lift.calibration_hint.')
    if add_high_res_detail:
        allowed = (*allowed, 'camera_lift.high_res_detail.')
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not key.startswith(allowed) for key in missing):
        raise ValueError('Mismatched driving and vector weights')
    model.vector_head.load_state_dict(vector['state_dict'])
    return model


def save_policy(path, base, model, head, epoch, core_cuts, native_cuts, provenance):
    blob = {**base, 'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()
                                 if not k.startswith('vector_head.')},
            'trained_routes':provenance['trained_routes'], 'validation_routes':provenance['validation_routes'],
            'semantic_vectors':{**base['semantic_vectors'], 'epoch':epoch, 'thresholds':core_cuts,
                                **provenance,'state_dict':{k:v.detach().cpu() for k,v in model.vector_head.state_dict().items()}},
            'traffic_vectors':{'schema':'town15-combined-traffic-vectors/v1','epoch':epoch,'calibration':base['calibration'],
                'heads':[{'state_dict':{k:v.detach().cpu() for k,v in head.state_dict().items()},
                          'temporal':True,'shared_bev':True,'epoch':epoch,'thresholds':native_cuts}],
                'thresholds':native_cuts,**provenance},
            'joint_training':{'epoch':epoch,'screened_for_planning':False}}
    if model.image_encoder_config:
        blob['image_encoder'] = model.image_encoder_config
    if model.camera_lift_config:
        blob['camera_lift'] = model.camera_lift_config
        blob['traffic_vectors']['detail_source'] = 'learned_camera_lift'
    if model.temporal_fusion_config:
        blob['temporal_fusion'] = model.temporal_fusion_config
    if model.calibration_hint_config:
        blob['calibration_hint'] = True
    if model.high_res_detail_config:
        blob['high_res_detail'] = True
    temporary = path.with_suffix('.tmp')
    torch.save(blob, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--traffic-checkpoint',type=Path,required=True)
    parser.add_argument('--driving-reference',type=Path,
                        help='Use the original driving checkpoint to screen continuations')
    parser.add_argument('--map',type=Path,required=True)
    parser.add_argument('--map-train',type=Path,nargs='+',required=True)
    parser.add_argument('--map-validation',type=Path,nargs='+',required=True)
    parser.add_argument('--drive-train',type=Path,nargs='+',required=True)
    parser.add_argument('--drive-validation',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=36)
    parser.add_argument('--stride',type=int,default=2)
    parser.add_argument('--validation-stride',type=int,default=1,
                        help='Use every Nth map and driving validation observation')
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--batch-size',type=int,default=24)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--cpu-bf16',action='store_true',help='Use BF16 for DINOv3 on compatible CPUs')
    parser.add_argument('--backbone-lr',type=float,default=.0003)
    parser.add_argument('--dinov3-weights',type=Path,help='Initialize ViT-S/16 with local timm safetensors')
    parser.add_argument('--dinov3-finetune-blocks',type=int,default=2)
    parser.add_argument('--dinov3-lr',type=float,default=.00002)
    parser.add_argument('--learn-camera-lift',action='store_true',
                        help='Replace calibrated camera sampling with cross-view and BEV attention')
    parser.add_argument('--learn-temporal-fusion',action='store_true',
                        help='Learn sensor-based history matching with odometry as an optional proposal')
    parser.add_argument('--odometry-augmentation',type=float,default=1.,
                        help='Strength of simulated odometry errors during learned temporal training')
    parser.add_argument('--odometry-warmup-epochs',type=int,
                        help='Use the optional odometry proposal for this many early epochs (default: half)')
    parser.add_argument('--camera-augmentation',type=float,default=0.,
                        help='Strength of view shifts and rolls shared by paired frames')
    parser.add_argument('--learn-calibration-hint',action='store_true',
                        help='Use noisy optional camera inputs as attention keys')
    parser.add_argument('--high-res-detail',action='store_true',
                        help='Let the marking detail head attend to features before coarse camera pooling')
    parser.add_argument('--freeze-image-backbone',action='store_true',
                        help='Freeze the DINO backbone while training the image neck and fusion')
    parser.add_argument('--calibration-loss-weight',type=float,default=0.,
                        help='Directly supervise residuals against the known injected calibration errors')
    parser.add_argument('--calibration-lr',type=float,
                        help='Learning rate for the calibration residual and confidence predictor')
    parser.add_argument('--camera-only-epochs',type=int,default=0,
                        help='Start with this many epochs using only the camera inputs')
    parser.add_argument('--lidar-dropout',type=float,default=0.,
                        help='Probability of masking both LiDAR frames per sample after camera-only training')
    parser.add_argument('--depth-captures',type=Path,nargs='+',
                        help='Training-only CARLA RGB and depth captures for camera supervision')
    parser.add_argument('--depth-weight',type=float,default=.35)
    parser.add_argument('--head-lr',type=float,default=.0008)
    parser.add_argument('--map-raster-weight',type=float,default=0.,
                        help='Train the shared feature with auxiliary spatial class footprints')
    parser.add_argument('--patience',type=int,default=6,help='Number of validation rounds without map improvement')
    args = parser.parse_args()
    if (min(args.epochs,args.threads,args.batch_size,args.stride,args.validation_stride,args.patience)<1
            or min(args.backbone_lr,args.head_lr,args.dinov3_lr)<=0 or args.dinov3_finetune_blocks<0
            or min(args.map_raster_weight,args.camera_augmentation,args.odometry_augmentation)<0
            or not np.isfinite(args.depth_weight) or args.depth_weight<=0 or args.output.exists()):
        parser.error('Use positive settings and a new output directory')
    torch.manual_seed(20261202)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA was requested but the device is unavailable')
    if args.cpu_bf16 and device.type!='cpu':
        parser.error('--cpu-bf16 requires --device cpu')
    base = torch.load(args.checkpoint, weights_only=True,map_location='cpu')
    initial = torch.load(args.traffic_checkpoint,weights_only=True,map_location='cpu')
    context = RoadContext(args.map.read_text())
    if 'joint_training' in initial:
        previous=initial['traffic_vectors']
        source=previous['heads'][0]
        initial={**source,'calibration':previous['calibration'],'trained_routes':previous['trained_routes'],
                 'map_sha256':base['semantic_vectors']['map_sha256']}
    if initial['calibration']!=base['calibration'] or initial['map_sha256']!=context.map_sha256 or not initial.get('temporal'):
        raise ValueError('A compatible temporal traffic checkpoint is required')
    replacement_encoder = None
    if args.dinov3_weights:
        from dinov3_camera import encoder_config
        replacement_encoder = encoder_config(args.dinov3_weights,args.dinov3_finetune_blocks)
    learned = args.learn_camera_lift or bool(base.get('camera_lift'))
    learned_temporal = args.learn_temporal_fusion or bool(base.get('temporal_fusion'))
    if learned_temporal and not learned:
        parser.error('Learned temporal fusion requires learned camera features')
    if not 0 <= args.camera_only_epochs < args.epochs or not 0 <= args.lidar_dropout < 1:
        parser.error('Camera-only epochs must leave a fusion stage, and dropout must be in [0, 1)')
    if args.camera_only_epochs and not learned_temporal:
        parser.error('Camera-only training requires learned temporal fusion')
    if args.lidar_dropout and not learned:
        parser.error('LiDAR dropout requires the learned camera lift')
    if args.depth_captures and not learned:
        parser.error('Depth supervision requires the learned camera lift')
    use_calibration_hint = args.learn_calibration_hint or base.get('calibration_hint', False)
    high_res_detail = args.high_res_detail or base.get('high_res_detail', False)
    if high_res_detail and not learned:
        parser.error('High-resolution detail requires the learned camera lift')
    if use_calibration_hint and not learned:
        parser.error('The calibration hint requires a learned camera lift')
    if not np.isfinite(args.calibration_loss_weight) or args.calibration_loss_weight < 0:
        parser.error('Calibration loss weight must be finite and nonnegative')
    if args.calibration_lr is not None and (not np.isfinite(args.calibration_lr) or args.calibration_lr <= 0):
        parser.error('Calibration learning rate must be finite and positive')
    if (args.calibration_loss_weight or args.calibration_lr is not None) and not use_calibration_hint:
        parser.error('Calibration loss and learning rate require the calibration hint')
    if args.odometry_warmup_epochs is not None and (
            not learned_temporal or not 0 <= args.odometry_warmup_epochs <= args.epochs):
        parser.error('Odometry warmup requires learned temporal fusion and cannot exceed total epochs')
    odometry_warmup = (args.odometry_warmup_epochs if args.odometry_warmup_epochs is not None
                       else (args.epochs + 1) // 2 if learned_temporal else 0)
    odometry_augmentation = args.odometry_augmentation if learned_temporal else 0.
    if args.camera_augmentation and not learned:
        parser.error('Camera augmentation for joint training requires learned detail inputs')
    if args.learn_camera_lift and not (replacement_encoder or base.get('image_encoder')):
        parser.error('The learned camera lift requires a DINOv3 encoder')
    image_size = (RAW_IMAGE_SIZE if learned else tuple(replacement_encoder['image_size'])
                  if replacement_encoder else camera_size(base))
    train_map, val_map = (VectorRecordings(paths,True,image_size) for paths in (args.map_train,args.map_validation))
    train_drive, val_drive = (Demonstrations(paths,True,image_size) for paths in (args.drive_train,args.drive_validation))
    sets = (train_map, val_map, train_drive, val_drive)
    rig = {**base, 'camera_lift':'learned'} if learned else base
    if any(not matches_sensor_rig(dataset.calibration,rig) for dataset in sets):
        raise ValueError('Training and checkpoint sensor rigs differ')
    train_routes={r['route'] for dataset in (train_map,train_drive) for r in dataset.routes}
    val_routes={r['route'] for dataset in (val_map,val_drive) for r in dataset.routes}
    if not train_routes or not val_routes or train_routes & val_routes:
        raise ValueError('Joint training requires disjoint training and validation recordings')
    for dataset, allowed in ((train_map,{'train'}),(val_map,{'validation','train'})):
        if any((r['site'] and r['site']['split'] not in allowed) or
               (r['map_sha256'] and r['map_sha256']!=context.map_sha256) for r in dataset.routes):
            raise ValueError('A recording violates its assigned split or map version')
    depth_data, depth_records = None, []
    if args.depth_captures:
        depth_data, depth_records = depth_recordings(args.depth_captures, train_routes, context.map_sha256)
    provenance={'trained_routes':sorted(train_routes|set(base['trained_routes'])),
                'validation_routes':sorted(val_routes),
                'initial_head_routes':sorted(set(base['semantic_vectors']['trained_routes'])
                                             |set(base['semantic_vectors'].get('initial_head_routes',()))
                                             |set(initial['trained_routes']))}
    args.output.mkdir(parents=True)
    replace_lift = args.learn_camera_lift and not base.get('camera_lift')
    replace_temporal = args.learn_temporal_fusion and not base.get('temporal_fusion')
    model=load_model(base,replacement_encoder,replace_lift,replace_temporal,
                     add_calibration_hint=args.learn_calibration_hint and not base.get('calibration_hint'),
                     add_high_res_detail=args.high_res_detail and not base.get('high_res_detail'))
    if args.cpu_bf16:
        if not model.image_encoder_config:
            parser.error('--cpu-bf16 requires DINOv3')
        model.image.cpu_bf16 = True
    if replacement_encoder:
        model.image.load_pretrained(args.dinov3_weights)
    if args.freeze_image_backbone:
        if not model.image_encoder_config:
            parser.error('Freezing the image backbone requires DINOv3')
        model.image.backbone.requires_grad_(False)
    if args.camera_only_epochs:
        # Start the LiDAR inputs at zero so their previous shortcut cannot reappear at the stage change.
        with torch.no_grad():
            model.camera_lift.lidar_query.weight.zero_()
            model.fuse[0][0].weight[:, -5:].zero_()
    model.to(device)
    map_calibration = model.camera_parameters(train_map.calibration)
    drive_calibration = model.camera_parameters(train_drive.calibration)
    val_calibration = model.camera_parameters(val_map.calibration)
    val_drive_calibration = model.camera_parameters(val_drive.calibration)
    if use_calibration_hint:
        calibration_rng = torch.Generator(device=device).manual_seed(20261203)

        def noisy_calibration(nominal, reflect):
            mirrored = reflect_camera_parameters(nominal)
            target = torch.where(reflect.to(device)[:, None, None], mirrored, nominal)
            return training_camera_parameters(target, calibration_rng), target
    head=TrafficVectorHead(temporal=True,shared_bev=True)
    missing, unexpected = head.load_state_dict(initial['state_dict'],strict=False)
    expected_missing=set() if initial.get('shared_bev') else {'bev_adapter.weight','bev_adapter.bias'}
    if set(missing)!=expected_missing or unexpected:
        raise ValueError('The warm start differs from the native traffic branch')
    centers=head.centers.numpy()
    head.to(device)
    projection=None if learned else TrafficProjection(base['calibration']).to(device)
    target=TrafficTargets(context)
    train_set, labels, _ = prepare_map(train_map,target,projection,centers,args.stride,True,
                                       raster=bool(args.map_raster_weight),calibration_mirror=use_calibration_hint)
    validation, refs, extra = prepare_map(val_map,target,projection,centers,args.validation_stride)
    included=tuple(kind for kind in SHAPES if any(f['kind']==kind for frame in labels for f in frame))
    loader_args={'batch_size':args.batch_size,'pin_memory':device.type=='cuda'}
    train_loader=DataLoader(train_set,shuffle=True,**loader_args)
    val_loader=DataLoader(validation,**loader_args)
    drive_train=DataLoader(train_drive,shuffle=True,**loader_args)
    drive_val=DataLoader(Subset(val_drive, range(0, len(val_drive), args.validation_stride)),**loader_args)
    if args.driving_reference or replacement_encoder or replace_lift or replace_temporal:
        reference = (torch.load(args.driving_reference,weights_only=True,map_location='cpu')
                     if args.driving_reference else base)
        if reference['calibration']!=base['calibration']:
            raise ValueError('The driving reference uses a different sensor rig')
        reference_size = camera_size(reference)
        reference_loader = drive_val
        if reference_size != image_size:
            reference_drive = Demonstrations(args.drive_validation,True,reference_size)
            reference_loader = DataLoader(Subset(reference_drive, range(0, len(reference_drive),
                                                                       args.validation_stride)),**loader_args)
        driving_reference_model = load_model(reference).to(device)
        if args.cpu_bf16 and driving_reference_model.image_encoder_config:
            driving_reference_model.image.cpu_bf16 = True
        baseline=evaluate(driving_reference_model,reference_loader,
                          camera_calibration=driving_reference_model.camera_parameters(val_drive.calibration))
        del driving_reference_model, reference_loader
    else:
        baseline=evaluate(model,drive_val,camera_calibration=val_drive_calibration)
    print(json.dumps({'device':str(device),'map_train_examples':len(train_set),'map_validation_examples':len(validation),
                      'baseline_driver':baseline}),flush=True)
    if model.topology_head:
        model.topology_head.requires_grad_(False)
    dino=[p for p in model.image.backbone.parameters() if p.requires_grad] if model.image_encoder_config else []
    dino_ids={id(p) for p in dino}
    backbone=[p for p in (*model.image.parameters(),*model.fuse.parameters()) if p.requires_grad and id(p) not in dino_ids]
    if learned:
        backbone.extend(model.camera_lift.parameters())
    if learned_temporal:
        backbone.extend(model.history_match.parameters())
    correction_parameters = []
    if args.calibration_lr is not None:
        correction_parameters = list(model.camera_lift.calibration_hint.correct.parameters())
        correction_ids = {id(p) for p in correction_parameters}
        backbone = [p for p in backbone if id(p) not in correction_ids]
    backbone_ids={id(p) for p in backbone}|dino_ids
    backbone_ids.update(id(p) for p in correction_parameters)
    decoder=[p for name,p in model.named_parameters()
             if p.requires_grad and id(p) not in backbone_ids and not name.startswith('vector_head.')]
    spatial_head=nn.Conv2d(48,len(ALL_KINDS),3,padding=1).to(device) if args.map_raster_weight else None
    spatial_weights=list(spatial_head.parameters()) if spatial_head is not None else []
    depth_head, depth_loader = None, None
    if depth_data is not None:
        depth_generator = torch.Generator().manual_seed(20261203)
        depth_loader = DataLoader(depth_data, batch_size=4, shuffle=True, generator=depth_generator,
                                  pin_memory=loader_args['pin_memory'])
        with torch.random.fork_rng(devices=[]):
            depth_head = CameraDepthHead().to(device)
        print(json.dumps({'camera_depth_pairs':len(depth_records),'depth_weight':args.depth_weight}),flush=True)
    head_weights=[*model.vector_head.parameters(), *head.parameters(), *spatial_weights]
    clip_parameters=[*model.parameters(), *head.parameters(), *spatial_weights]
    if depth_head is not None:
        head_weights.extend(depth_head.parameters())
        clip_parameters.extend(depth_head.parameters())
    groups=[{'params':backbone,'lr':args.backbone_lr}, {'params':decoder,'lr':.00018},
            {'params':head_weights,'lr':args.head_lr}]
    if correction_parameters:
        groups.append({'params':correction_parameters,'lr':args.calibration_lr})
    if dino:
        groups.append({'params':dino,'lr':args.dinov3_lr})
    optimizer=torch.optim.AdamW(groups,weight_decay=.0002)
    eta_min=min(.00004,args.dinov3_lr/5) if dino else .00004
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=eta_min)
    report={'schema':'town15-joint-bev-training/v1',**provenance,'device':str(device),'baseline_driver':baseline,
            'cpu_bf16':args.cpu_bf16,
            'starting_checkpoint':str(args.checkpoint),'starting_traffic_checkpoint':str(args.traffic_checkpoint),
            'image_encoder':model.image_encoder_config,
            'camera_lift':model.camera_lift_config,'camera_augmentation':args.camera_augmentation,
            'high_res_detail':high_res_detail,'freeze_image_backbone':args.freeze_image_backbone,
            'calibration_hint':use_calibration_hint,
            'calibration_loss_weight':args.calibration_loss_weight,'calibration_lr':args.calibration_lr,
            'temporal_fusion':model.temporal_fusion_config,'odometry_augmentation':odometry_augmentation,
            'odometry_warmup_epochs':odometry_warmup,
            'camera_only_epochs':args.camera_only_epochs,'lidar_dropout':args.lidar_dropout,
            'batch_size':args.batch_size,'stride':args.stride,'validation_stride':args.validation_stride,
            'backbone_lr':args.backbone_lr,'head_lr':args.head_lr,
            'training_labels':dict(Counter(f['kind'] for frame in labels for f in frame)),
            'map_raster_weight':args.map_raster_weight,
            'validation_labels':dict(Counter(f['kind'] for frame in refs for f in frame)),
            'screen':{'match_m':MATCH_M,'precision':SCREEN_MIN_PRECISION,'recall':SCREEN_MIN_RECALL},
            'epochs':[]}
    if depth_records:
        report['camera_depth'] = {'weight':args.depth_weight, 'pairs':depth_records}
    if use_calibration_hint:
        report['calibration_noise_limits'] = dict(zip(('x_m','y_m','z_m','yaw_rad','pitch_rad','roll_rad',
                                                       'fov_rad','cx_normalized','cy_normalized'),NOISE_LIMITS))
    best, best_map, stalled = -1., -1., 0
    for epoch in range(1,args.epochs+1):
        started=time.monotonic()
        camera_only = epoch <= args.camera_only_epochs
        use_proposal = epoch <= odometry_warmup and not camera_only
        drop_rate = 1. if camera_only else args.lidar_dropout
        model.train()
        head.train()
        drive_batches=iter(drive_train)
        if depth_loader is not None:
            depth_batches = iter(depth_loader)
            depth_total = 0.
        total=np.zeros(4)
        map_dropped = drive_dropped = drive_seen = 0
        calibration_total = 0.
        for batch in train_loader:
            rgb,lidar,motion,native,present,offsets,styles,heatmap,cells,points,*raster = (
                value.to(device,non_blocking=True) for value in batch)
            camera_hint = calibration_target = None
            if use_calibration_hint:
                camera_hint, target_parameters = noisy_calibration(map_calibration, raster.pop())
                if args.calibration_loss_weight:
                    calibration_target = target_parameters
            optimizer.zero_grad(set_to_none=True)
            lidar, masked = drop_lidar(lidar, drop_rate)
            map_dropped += masked
            if args.camera_augmentation:
                rgb=camera_image_drift(rgb,args.camera_augmentation,random=True)
            if use_proposal and odometry_augmentation:
                motion=perturb_odometry(motion,odometry_augmentation)
            bev,detail,*supervision=model.encode_bev(
                rgb,lidar,motion,return_detail=True,use_odometry_prior=use_proposal,
                camera_calibration=camera_hint,calibration_target=calibration_target)
            core=vector_loss(model.vector_head(model.vector_features(bev,rgb,lidar)),present,offsets,styles)
            native_loss=traffic_loss(head(detail if detail is not None else native.float(),bev),
                                     heatmap,cells,points,included,geometry_aware=True)
            dense_loss=raster_loss(spatial_head(bev),raster[0]) if spatial_head is not None else core.new_zeros(())
            map_loss=.70*core+native_loss+args.map_raster_weight*dense_loss
            if 'map_gradient' not in report:
                image_probe = model.image.backbone.blocks[-1].attn.qkv.weight if dino else backbone[0]
                probes={'camera_encoder':image_probe,'camera_lidar_fusion':model.fuse[0][0].weight}
                if learned:
                    probes['cross_view_attention']=model.camera_lift.view_attention.in_proj_weight
                if learned_temporal:
                    probes['history_offset']=model.history_match.offsets[-1].weight
                if use_calibration_hint:
                    probes['calibration_correction']=model.camera_lift.calibration_hint.correct[-1].weight
                if high_res_detail:
                    probes['high_res_marking_attention']=model.camera_lift.high_res_detail.attention.in_proj_weight
                grads=torch.autograd.grad(map_loss,tuple(probes.values()),retain_graph=True)
                norm=[float(g.detach().norm()) for g in grads]
                if not all(value>0 and np.isfinite(value) for value in norm):
                    raise RuntimeError('Map supervision failed to reach the camera or LiDAR fusion encoder')
                report['map_gradient']=dict(zip(probes,norm))
            driving=next(drive_batches,None)
            if driving is None:
                drive_batches=iter(drive_train)
                driving=next(drive_batches)
            camera,scan,movement,state,action,path,valid,weight,_=driving
            mirrored = mirror_examples(camera,scan,movement,state,action,path)
            camera,scan,movement,state,action,path,valid,weight=(
                value.to(device,non_blocking=True) for value in (camera,scan,movement,state,action,path,valid,weight))
            scan, masked = drop_lidar(scan, drop_rate)
            drive_dropped += masked
            drive_seen += len(scan)
            if args.camera_augmentation:
                camera=camera_image_drift(camera,args.camera_augmentation,random=True)
            if use_proposal and odometry_augmentation:
                movement=perturb_odometry(movement,odometry_augmentation)
            driving_hint = noisy_calibration(drive_calibration, mirrored)[0] if use_calibration_hint else None
            predicted,trajectory=model(camera,scan,movement,state,use_odometry_prior=use_proposal,
                                       camera_calibration=driving_hint)
            driving_loss=loss_fn(predicted,trajectory,action,path,valid,weight)
            loss=map_loss+2.*driving_loss
            if supervision:
                calibration_loss, = supervision
                if 'direct_calibration_gradient' not in report:
                    corrector = model.camera_lift.calibration_hint.correct[-1].weight
                    gradient, = torch.autograd.grad(calibration_loss, corrector, retain_graph=True)
                    norm=float(gradient.detach().norm())
                    if not np.isfinite(norm) or norm<=0:
                        raise RuntimeError('Direct supervision failed to reach the calibration correction')
                    report['direct_calibration_gradient'] = norm
                loss = loss + args.calibration_loss_weight * calibration_loss
                calibration_total += float(calibration_loss.detach())
            if depth_loader is not None:
                depth_batch = next(depth_batches, None)
                if depth_batch is None:
                    depth_batches = iter(depth_loader)
                    depth_batch = next(depth_batches)
                depth_loss = depth_head.supervision(model, *(value.to(device,non_blocking=True)
                                                             for value in depth_batch))
                if 'depth_gradient' not in report['camera_depth']:
                    gradient, = torch.autograd.grad(depth_loss, model.camera_lift.image_tokens.weight,
                                                     retain_graph=True)
                    depth_norm = float(gradient.detach().norm())
                    if not np.isfinite(depth_norm) or depth_norm<=0:
                        raise RuntimeError('Depth supervision failed to reach the shared camera features')
                    report['camera_depth']['depth_gradient'] = depth_norm
                loss = loss + args.depth_weight * depth_loss
                depth_total += float(depth_loss.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip_parameters,5.)
            optimizer.step()
            total += [float(l.detach()) for l in (core,native_loss,driving_loss,dense_loss)]
        scheduler.step()
        entry={'epoch':epoch,'losses':dict(zip(('core_map','traffic_map','driving','raster_map'),(total/len(train_loader)).tolist()))}
        if depth_loader is not None:
            entry['losses']['camera_depth'] = depth_total/len(train_loader)
        if args.calibration_loss_weight:
            entry['losses']['calibration_correction'] = calibration_total/len(train_loader)
        if args.camera_only_epochs or args.lidar_dropout:
            entry.update(stage='camera_only' if camera_only else 'fusion',
                         lidar_masks={'map':[map_dropped,len(train_set)], 'driving':[drive_dropped,drive_seen]})
        if epoch == 1 or epoch % 3 == 0 or epoch in (args.camera_only_epochs, args.epochs):
            scores,core_cuts,native_cuts,heads=assess_map(
                model,head,val_loader,refs,extra,included,device,camera_only=camera_only,
                camera_calibration=val_calibration)
            driving=evaluate(model,drive_val,camera_only=camera_only,camera_calibration=val_drive_calibration)
            stability=driver_stable(driving,baseline)
            ready=stability and supports_planning(scores)
            macro=sum(s['f1'] for s in scores.values() if s['targets'])/max(1,sum(bool(s['targets']) for s in scores.values()))
            entry.update(map=scores,head_comparison=heads,core_thresholds=core_cuts,traffic_thresholds=native_cuts,
                         driving=driving,driver_stability=stability,validation_screen_passed=ready,macro_f1=macro)
            if epoch == args.camera_only_epochs:
                save_policy(args.output/'camera-only.pt',base,model,head,epoch,core_cuts,native_cuts,provenance)
                report['camera_only_checkpoint_epoch']=epoch
            if not camera_only and macro > best_map:
                best_map=macro
                report['best_map_epoch']=epoch
                save_policy(args.output/'map-best.pt',base,model,head,epoch,core_cuts,native_cuts,provenance)
                stalled=0
            elif not camera_only:
                stalled+=1
            if not camera_only and stability and macro > best:
                best=macro
                report['best_stable_epoch']=epoch
                save_policy(args.output/'policy.pt',base,model,head,epoch,core_cuts,native_cuts,provenance)
            if ready and not use_proposal and not camera_only:
                report['termination']='passed_validation_screen'
            elif not camera_only and not use_proposal and epoch>=18 and stalled>=args.patience:
                report['termination']='validation_plateau'
            if epoch == args.epochs or 'termination' in report:
                save_policy(args.output/'last.pt',base,model,head,epoch,core_cuts,native_cuts,provenance)
                report['last_checkpoint_epoch']=epoch
        entry['seconds']=round(time.monotonic()-started,2)
        report['epochs'].append(entry)
        temporary=args.output/'training.tmp'
        temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        temporary.replace(args.output/'training.json')
        print(json.dumps({key:entry[key] for key in ('epoch','losses','seconds')},
            allow_nan=False),json.dumps({k:round(v['f1'],3) for k,v in entry.get('map',{}).items()}),
            entry.get('driver_stability'),flush=True)
        if 'termination' in report:
            break


if __name__ == '__main__':
    main()
