"""Evaluate a Town15 free-space head and export same-frame RGB and BEV rasters."""

import argparse
from base64 import b64encode
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from torch.nn import functional as F

from bev_policy import camera_size
from bev_vector_recordings import temporal_pairs
from export_road_context import RoadContext
from freespace_head import CLASSES, FREE, OCCUPANCY_CLASSES, OUTSIDE_ROAD, SIZE, FreespaceHead, occupancy_probabilities
from freespace_targets import FreespaceTargets
from town15_fit_cache import atomic_json
from train_bev import read_sensors
from train_freespace import accumulate, summarize
from train_joint_bev import load_model
from train_town15_elements import read_route


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    base = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    record = torch.load(args.head,map_location='cpu',weights_only=True)
    with args.checkpoint.open('rb') as stream:
        if file_digest(stream,'sha256').hexdigest() != record['base_sha256']:
            raise ValueError('The free-space head was trained against a different backbone')
    context = RoadContext(args.map.read_text())
    coverage = json.loads(args.coverage.read_text())
    if coverage['map_sha256'] != context.map_sha256:
        raise ValueError('Town15 map and coverage references do not match')
    labeler = FreespaceTargets(context,coverage)
    policy = load_model(base).eval().to(args.device)
    head = FreespaceHead.from_checkpoint(record).eval().to(args.device)
    known_train = set(base['trained_routes'])
    frame_count = 0
    routes, samples = [], []
    confusion = np.zeros((len(CLASSES),len(CLASSES)),dtype=np.int64)
    occupancy_confusion = np.zeros((3,3),dtype=np.int64)
    tallies = np.zeros((2 if policy.topology_head is not None else 1,2),dtype=np.int64)
    if args.viewer is not None:
        args.viewer.mkdir()
        (args.viewer/'images').mkdir()
    for directory in args.recordings:
        rig, rows = read_route(directory,context,base)
        manifest = json.loads((directory/'manifest.json').read_text())
        route = manifest['route']['id']
        if route in known_train or (manifest.get('site') and manifest['site']['split']!='test'):
            raise ValueError(f'Expected a fixed Town15 test recording outside training: {route}')
        take = np.arange(0,len(rows),args.stride)
        pairs,motion = temporal_pairs({'rows':rows,'time':[r['sim_time_s'] for r in rows]},take)
        calibration = policy.camera_parameters(rig)
        source = {}
        for index in np.unique(pairs):
            row = rows[index]
            if any(abs(stamp-row['sim_time_s'])>.003 for stamp in row['capture_times_s'].values()):
                raise ValueError(f'Sensor observations are not synchronized in {route}, {row["frame"]}')
            source[index] = read_sensors(directory,row,rig,True,camera_size(base))
        grids, roads, fitted_planes = [], [], 0
        for index in take:
            row = rows[index]
            cloud = np.load(directory/row['files']['lidar'],allow_pickle=False)
            state,road,fitted = labeler.label(row['label_pose'],cloud,rig['lidar'])
            grids.append(state)
            roads.append(road)
            fitted_planes += int(fitted)
        route_confusion,route_tallies = np.zeros_like(confusion),np.zeros_like(tallies)
        for start in range(0,len(pairs),args.batch_size):
            selection = slice(start,start+args.batch_size)
            block = pairs[selection]
            inputs = [[source[i] for i in pair] for pair in block]
            rgb,lidar = (torch.as_tensor(np.stack([np.stack([sensor[channel] for sensor in pair]) for pair in inputs]),
                                         device=args.device) for channel in (0,1))
            odom = torch.as_tensor(motion[selection],device=args.device)
            state,road = (torch.as_tensor(np.stack(values[selection]),device=args.device) for values in (grids,roads))
            with torch.autocast(args.device,dtype=torch.bfloat16,enabled=args.device=='cuda'):
                shared,detail = policy.encode_bev(rgb,lidar,odom,return_detail=True,camera_calibration=calibration,
                                                  use_odometry_prior=base.get('use_odometry_prior',False))
                logits,road_logits = head(shared,detail)
                old_road = None
                if policy.topology_head is not None:
                    old_logits = policy.topology_head(shared)[:,:1].float()
                    old_road = F.interpolate(old_logits,size=(SIZE,SIZE),mode='bilinear',align_corners=False)[:,0].sigmoid()
                    old_road = old_road >= base['topology']['thresholds'][0]
            counts,stats = accumulate(logits,road_logits,state,road,old_road)
            route_confusion += counts
            route_tallies += stats
            probabilities = logits.float().softmax(1)
            occupancy = occupancy_probabilities(probabilities)
            occupancy_estimate = occupancy.argmax(1)
            occupancy_truth = torch.where(state == OUTSIDE_ROAD,FREE,state)
            occupancy_confusion += torch.bincount((occupancy_truth.long()*3+occupancy_estimate).flatten(),minlength=9).reshape(3,3).cpu().numpy()
            if args.viewer is not None:
                estimates = logits.argmax(1).byte().cpu().numpy()
                confidence = probabilities[:,FREE].mul(255).round().byte().cpu().numpy()
                occupied_confidence = occupancy[:,2].mul(255).round().byte().cpu().numpy()
                occupancy_estimate = occupancy_estimate.byte().cpu().numpy()
                for index,ref,pred,probability,occ,prob_occ in zip(take[selection],grids[selection],estimates,confidence,
                                                                   occupancy_estimate,occupied_confidence,strict=True):
                    row = rows[index]
                    filename = f'images/{len(samples):04d}.jpg'
                    copyfile(directory/row['files']['front'],args.viewer/filename)
                    samples.append({'route':route,'frame':row['frame'],'sim_time_s':row['sim_time_s'],'image':filename,
                       **{name:b64encode(value.tobytes()).decode('ascii') for name,value in
                          (('labels',ref),('prediction',pred),('free_probability',probability),
                           ('occupancy',occ),('occupied_probability',prob_occ))}})
        confusion += route_confusion
        tallies += route_tallies
        frame_count += len(take)
        routes.append({'route':route,'frames':len(take),'ground_fits':fitted_planes,
                       **summarize(route_confusion,route_tallies)})
        print(json.dumps({'route':route,'frames':len(take),'free_iou':routes[-1]['classes']['free']['iou'],
                          'occupied_iou':routes[-1]['classes']['occupied']['iou']}),flush=True)
    result = {'frames':frame_count,'epoch':record['epoch'],'device':args.device,'routes':routes,
              'labels':'LiDAR returns and offline audited Town15 lane polygons',**summarize(confusion,tallies)}
    diagonal = occupancy_confusion.diagonal()
    union = occupancy_confusion.sum(0) + occupancy_confusion.sum(1) - diagonal
    result['occupancy'] = {'class_ids':OCCUPANCY_CLASSES,'confusion':occupancy_confusion.tolist(),
                           'iou':dict(zip(OCCUPANCY_CLASSES,(diagonal/np.maximum(union,1)).tolist()))}
    atomic_json(args.output,result)
    if args.viewer is not None:
        atomic_json(args.viewer/'replay.json',{'schema':'town15-freespace/v1','class_ids':CLASSES,'grid_shape':[SIZE,SIZE],
                    'occupancy_class_ids':OCCUPANCY_CLASSES,
                    'bounds_m':record['bounds_m'],'coordinates':'ego heading, x forward, y right',
                    'encoding':'row-major uint8, base64; free_probability uses 0–255',
                    'scores':result,'frames':samples})
        copyfile(Path(__file__).with_name('town15_freespace_viewer.html'),args.viewer/'index.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','head','map','coverage','output'):
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--recordings',type=Path,nargs='+',required=True)
    parser.add_argument('--viewer',type=Path)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--stride',type=int,default=1)
    parser.add_argument('--batch-size',type=int,default=8)
    args = parser.parse_args()
    if min(args.stride,args.batch_size)<1 or args.output.exists():
        parser.error('Choose a positive stride and batch size and a new report path')
    evaluate(args)
