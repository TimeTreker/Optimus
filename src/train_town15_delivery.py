"""Jointly fine-tune driving, road elements and optional directed lane topology."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, Subset, default_collate

from bev_policy import camera_size, matches_sensor_rig
from camera_calibration_hint import training_camera_parameters
from export_road_context import RoadContext
from lane_graph import DirectedLaneHead, graph_loss
from lane_graph_metrics import LaneGraphMetrics
from lane_graph_targets import LaneGraphTargets
from learned_temporal_fusion import perturb_odometry
from town15_element_targets import GEOMETRIES, SHAPES, STYLED, Town15ElementTargets
from traffic_vectors import TrafficVectorHead, traffic_loss
from train_bev import Demonstrations, evaluate, loss_fn
from train_bev_vectors import metrics as vector_metrics
from train_joint_bev import SCREEN_MIN_PRECISION, SCREEN_MIN_RECALL, load_model
from train_town15_elements import CUTS, record_targets, style_loss


class JointObservations(Dataset):
    def __init__(self, driving, targets, centers, lane_targets=None):
        self.driving = driving
        self.targets = targets
        self.centers = centers
        self.lane_targets = lane_targets

    def __len__(self):
        return len(self.driving)

    def __getitem__(self, index):
        episode,index_in_episode = self.driving.indices[index]
        pose = self.driving.episodes[episode]['rows'][index_in_episode]
        valid = 'label_pose' in pose
        road = self.targets.frame(pose) if valid else []
        graph = self.lane_targets(pose['label_pose']) if valid and self.lane_targets is not None else None
        return (*self.driving[index],np.bool_(valid),*record_targets(road,self.centers)),graph


class GraphValidation(Dataset):
    def __init__(self, driving, targets, elements):
        self.driving = driving
        self.targets = targets
        self.elements = elements

    def __len__(self):
        return len(self.driving)

    def __getitem__(self, index):
        episode,frame = self.driving.indices[index]
        row = self.driving.episodes[episode]['rows'][frame]
        return self.driving[index][:3],(self.targets(row['label_pose']),self.elements.frame(row))


def graph_collate(batch):
    data,graphs = zip(*batch,strict=True)
    return default_collate(data),graphs


def select_graph_validation(survey, context, training, holdout_paths, max_routes, navigation_osm=None):
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    from shapely.geometry import LineString
    from shapely.ops import unary_union
    from collect_semantic_sites import SEPARATION_M
    from collect_town15_expert import protected_route_geometry

    def physical_path(rows):
        return LineString([row['label_pose']['xyz_m'][:2] for row in rows])

    trained = unary_union([physical_path(episode['rows']) for episode in training.episodes
                           if all('label_pose' in row for row in episode['rows'])])
    planner = GlobalRoutePlanner(context.map,2.)
    tests = protected_route_geometry(context.map,planner,{'sites':[]},holdout_paths,navigation_osm)
    selected = []
    for directory in sorted(path.parent for path in survey.glob('expert-*/manifest.json')):
        info = json.loads((directory/'manifest.json').read_text())
        if (info.get('map_sha256')!=context.map_sha256 or info['route'].get('coverage_split')!='survey'
                or info['status']!='complete' or info['collision_events'] or info.get('sensor_mode')!='fusion'):
            continue
        rows = [json.loads(line) for line in (directory/'samples.jsonl').read_text().splitlines()]
        shape = physical_path(rows)
        if (not trained.is_empty and shape.distance(trained)<SEPARATION_M) or (
                not tests.is_empty and shape.distance(tests)<SEPARATION_M):
            continue
        if all(shape.distance(other) >= 40. for _,other in selected):
            selected.append((directory,shape))
        if len(selected)>=max_routes:
            break
    if not selected:
        raise RuntimeError('Directed graph validation requires a separate physical Town15 survey corridor')
    return [path for path,_ in selected]


@torch.inference_mode()
def validate_graph(model, head, elements, thresholds, included, batches, calibration, device, use_odometry_prior):
    model.eval()
    head.eval()
    elements.eval()
    stats = LaneGraphMetrics()
    total = torch.zeros(3,device=device)
    frames = 0
    predictions, references = [], []
    minimums = {kind:min(thresholds[kind],min(CUTS)) for kind in included}
    for inputs,truth in batches:
        inputs = [value.to(device,non_blocking=True) for value in inputs]
        shared,detail = model.encode_bev(*inputs,return_detail=True,camera_calibration=calibration,
                                         use_odometry_prior=use_odometry_prior)
        graphs, labels = zip(*truth,strict=True)
        prediction = head(shared, detail)
        target = [{key:value.to(device,non_blocking=True) for key,value in graph.items()} for graph in graphs]
        total += graph_loss(prediction,target) * len(target)
        for index,item in enumerate(graphs):
            stats.update(head.decode(prediction,index),item)
        predictions.extend(elements.decode(elements(detail,shared),minimums))
        references.extend(labels)
        frames += len(truth)
    scores = stats.report()
    scores['loss'] = (total / frames).sum().item()
    observed_kinds = {label['kind'] for frame in references for label in frame}
    calibrate = tuple(kind for kind in included if kind in observed_kinds)
    by_class, adjusted = vector_metrics(predictions,references,kinds=calibrate,score_cuts=CUTS,match_m=.5,
                                        screen=(SCREEN_MIN_PRECISION,SCREEN_MIN_RECALL),style_kinds=STYLED)
    uncalibrated,_ = vector_metrics(predictions,references,thresholds,
                                    kinds=tuple(kind for kind in thresholds if kind not in adjusted),
                                    match_m=.5,style_kinds=STYLED)
    by_class.update(uncalibrated)
    supported = [row['f1'] for row in by_class.values() if row['targets']]
    road_scores = {'frames':frames,'match_m':.5,'classes':by_class,
                   'thresholds':{**thresholds,**adjusted},'threshold_calibration_classes':calibrate,
                   'macro_f1':float(np.mean(supported)) if supported else None}
    return scores,road_scores


def subset(dataset, limit):
    if limit is None or limit>=len(dataset):
        return dataset
    return Subset(dataset,np.linspace(0,len(dataset),limit,endpoint=False,dtype=int).tolist())


class RotatingFrameSampler(Sampler):
    def __init__(self, size, stride):
        self.size = size
        self.stride = stride
        self.phase = 0

    def __iter__(self):
        indices = range(self.phase,self.size,self.stride)
        return (indices[index] for index in torch.randperm(len(indices)).tolist())

    def __len__(self):
        return len(range(self.phase,self.size,self.stride))


def save(path,model,elements,element_base,base,epoch,training,validation,head=None,graph_routes=(),
         use_odometry_prior=False,element_thresholds=None):
    thresholds = element_thresholds if element_thresholds is not None else element_base['thresholds']
    traffic = {**base['traffic_vectors'],'heads':[{**element_base,'thresholds':thresholds,
                'state_dict':{key:value.detach().cpu() for key,value in elements.state_dict().items()}}],
               'thresholds':thresholds}
    checkpoint = {**base,'epoch':epoch,'state_dict':{name:tensor.detach().cpu()
                  for name,tensor in model.state_dict().items() if not name.startswith('vector_head.')},
                  'traffic_vectors':traffic,
                  'use_odometry_prior':use_odometry_prior,
                  'trained_routes':sorted(set(base['trained_routes']) | {x['route'] for x in training.routes}),
                  'validation_routes':sorted(set(base['validation_routes']) | {x['route'] for x in validation.routes} | set(graph_routes))}
    if head is not None:
        checkpoint['directed_lane_graph'] = {'config':head.config, 'thresholds':head.decode_thresholds,
                                             'state_dict':{key:value.detach().cpu() for key,value in head.state_dict().items()}}
    temporary=path.with_suffix('.tmp')
    torch.save(checkpoint,temporary)
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','element-checkpoint','map','expert','coverage','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--legacy-train',type=Path,nargs='*',default=[])
    parser.add_argument('--validation',type=Path,nargs='+',required=True)
    parser.add_argument('--held-out',type=Path,nargs='*',default=[])
    parser.add_argument('--graph-survey',type=Path,help='Verified Town15 survey runs for lane-graph model selection')
    parser.add_argument('--graph-validation-routes',type=int,default=8)
    parser.add_argument('--graph-warmup-epochs',type=int,default=2)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--threads',type=int,default=10)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=6)
    parser.add_argument('--epochs',type=int,default=24)
    parser.add_argument('--patience',type=int,default=6)
    parser.add_argument('--train-sample-limit',type=int)
    parser.add_argument('--validation-sample-limit',type=int)
    parser.add_argument('--training-stride',type=int,default=1)
    args=parser.parse_args()
    if args.training_stride < 1 or args.graph_validation_routes < 1 or args.graph_warmup_epochs < 0:
        parser.error('Expected a positive training stride and graph validation count, with nonnegative graph warmup')
    torch.manual_seed(4031)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device=torch.device(args.device)
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    element_base=torch.load(args.element_checkpoint,map_location='cpu',weights_only=True)
    coverage=json.loads(args.coverage.read_text())
    context=RoadContext(args.map.read_text())
    if coverage['map_sha256']!=context.map_sha256:
        raise ValueError('Capture coverage refers to a different map')
    demonstrations=sorted(path.parent for path in args.expert.glob('expert-*/manifest.json'))
    if not demonstrations:
        raise RuntimeError('No newly recorded expert drives are available for fine-tuning')
    for directory in demonstrations:
        manifest=json.loads((directory/'manifest.json').read_text())
        if (manifest.get('map_sha256')!=context.map_sha256 or manifest['route'].get('coverage_split')!='train'
                or not manifest['expert'].startswith('CARLA BehaviorAgent')):
            raise ValueError(f'Unverified training demonstration {directory}')
    training, validation=(Demonstrations(paths,True,camera_size(base),lazy=True)
                          for paths in ([*args.legacy_train,*demonstrations],args.validation))
    train_ids,val_ids=({item['route'] for item in split.routes} for split in (training,validation))
    holdout={json.loads(path.read_text())['id'] for path in args.held_out}
    if train_ids & val_ids or holdout & (train_ids | val_ids | set(base['trained_routes']) | set(base['validation_routes'])):
        raise ValueError('Held-out routes must be excluded from training and model selection')
    if not matches_sensor_rig(training.calibration,base) or not matches_sensor_rig(validation.calibration,base):
        raise ValueError('Driving observations do not match the TemporalBEV sensor rig')
    if training.calibration!=validation.calibration:
        raise ValueError('Training and validation used different camera parameters')
    model=load_model(base).to(device)
    model.image.cpu_bf16=device.type=='cpu'
    model.image.backbone.requires_grad_(False)
    model.image.backbone.blocks[-1].requires_grad_(True)
    model.vector_head.requires_grad_(False)
    elements=TrafficVectorHead(True,True,shapes=SHAPES,geometries=GEOMETRIES,style_kinds=STYLED).to(device)
    elements.load_state_dict(element_base['state_dict'])
    head = lane_targets = graph_batches = None
    graph_route_ids = []
    if args.graph_survey:
        head = DirectedLaneHead().to(device)
        lane_targets = LaneGraphTargets(context,head.points,coverage=coverage)
        navigation_osm = args.map.with_name('Town15-navigation.osm')
        graph_paths = select_graph_validation(args.graph_survey,context,training,args.held_out,args.graph_validation_routes,
                                              navigation_osm if navigation_osm.is_file() else None)
        graph_validation = Demonstrations(graph_paths,True,camera_size(base),lazy=True)
        graph_route_ids = [item['route'] for item in graph_validation.routes]
        if (not graph_route_ids or set(graph_route_ids) & (train_ids | holdout)
                or graph_validation.calibration!=training.calibration):
            raise ValueError('Directed graph validation overlaps training or uses different sensors')
        print(json.dumps({'directed_graph_validation_routes':graph_route_ids}),flush=True)
    target=Town15ElementTargets(context,coverage=coverage)
    included=tuple(kind for kind,count in target.inventory.items() if count)
    optimizer=torch.optim.AdamW([{'params':[param for name,param in model.named_parameters()
                                            if param.requires_grad and not name.startswith('image.backbone.')],'lr':.00015},
                                  {'params':model.image.backbone.blocks[-1].parameters(),'lr':.00001},
                                  {'params':elements.parameters(),'lr':.0003}],weight_decay=.0002)
    if head is not None:
        optimizer.add_param_group({'params':head.parameters(),'lr':.0003})
    data=JointObservations(training,target,elements.centers.detach().cpu().numpy(),lane_targets)
    options={'batch_size':args.batch_size,'num_workers':args.workers,'pin_memory':device.type=='cuda',
             'persistent_workers':args.workers>0}
    train_data = subset(data,args.train_sample_limit)
    if not len(train_data):
        raise ValueError('No valid Town15 training frames were selected')
    sampler = RotatingFrameSampler(len(train_data),min(args.training_stride,len(train_data)))
    train=DataLoader(train_data,sampler=sampler,collate_fn=graph_collate,**options)
    validation_data=DataLoader(subset(validation,args.validation_sample_limit),**options)
    thresholds = {kind:element_base['thresholds'].get(kind,.90) for kind in SHAPES}
    if head is not None:
        graph_batches = DataLoader(subset(GraphValidation(graph_validation,lane_targets,target),args.validation_sample_limit),
                                   collate_fn=graph_collate,**options)
    calibration=model.camera_parameters(training.calibration)
    use_odometry_prior = head is not None and model.history_match is not None
    calibration_rng = torch.Generator(device=device).manual_seed(4032)
    args.output.mkdir(parents=True,exist_ok=False)
    history=[]
    best=float('inf')
    best_epoch=None
    running_gradients={}
    graph_gradient = None
    for epoch in range(1,args.epochs+1):
        sampler.phase = (epoch-1) % sampler.stride
        model.train()
        elements.train()
        total=Counter()
        if head is not None:
            head.train()
        for step,(batch,graphs) in enumerate(train,1):
            rgb,lidar,motion,state,action,path,valid,weight,_,map_valid,heat,cells,points,styles=(
                value.to(device,non_blocking=True) for value in batch)
            optimizer.zero_grad(set_to_none=True)
            if use_odometry_prior:
                motion = perturb_odometry(motion,1.)
            hint = calibration
            if head is not None and calibration is not None:
                hint = training_camera_parameters(calibration.expand(len(rgb),-1,-1),calibration_rng)
            shared,detail=model.encode_bev(rgb,lidar,motion,return_detail=True,camera_calibration=hint,
                                          use_odometry_prior=use_odometry_prior)
            driving=loss_fn(*model.decode_drive(shared,lidar,state),action,path,valid,weight)
            road_loss=driving.new_zeros(())
            if map_valid.any():
                boxes=elements(detail[map_valid],shared[map_valid])
                payload=[value[map_valid] for value in (heat,cells,points,styles)]
                road_loss=traffic_loss(boxes,*payload[:3],included,shapes=SHAPES,geometries=GEOMETRIES,
                                       geometry_aware=True,balance_confidence=True)
                road_loss=road_loss+.3*style_loss(boxes,payload[1],payload[3],included)
            loss=driving+.20*road_loss
            graph_losses = driving.new_zeros(3)
            has_graphs = head is not None and any(graph is not None for graph in graphs)
            if has_graphs:
                graphs = [{key:value.to(device,non_blocking=True) for key,value in item.items()}
                          if item is not None else None for item in graphs]
                graph_features = shared.detach() if epoch<=args.graph_warmup_epochs else shared
                graph_detail = detail.detach() if detail is not None and epoch<=args.graph_warmup_epochs else detail
                graph_losses = graph_loss(head(graph_features,graph_detail),graphs)
                lane,geometry,successor = graph_losses.unbind()
                loss = loss + .25 * (lane + .75 * geometry + 2. * successor)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite joint driving loss')
            loss.backward()
            if not running_gradients:
                for name,layer in (('camera_transformer_last_block',model.image.backbone.blocks[-1]),
                                   ('learned_camera_bev',model.camera_lift),('drive_head',model.head)):
                    running_gradients[name]=sum(float(p.grad.detach().norm()) for p in layer.parameters() if p.grad is not None)
                if not all(value>0 for value in running_gradients.values()):
                    raise RuntimeError('Joint supervision did not reach all driving model stages')
            if has_graphs and graph_gradient is None:
                graph_gradient = sum(float(p.grad.detach().norm()) for p in head.parameters() if p.grad is not None)
            torch.nn.utils.clip_grad_norm_([param for group in optimizer.param_groups for param in group['params']],5.)
            optimizer.step()
            total.update({'driving':float(driving.detach()),'map':float(road_loss.detach())})
            if head is not None:
                total.update(dict(zip(('lane_existence','lane_geometry','lane_successors'),graph_losses.detach().tolist(),strict=True)))
            if step%500==0:
                print(json.dumps({'epoch':epoch,'batches':step,'total_batches':len(train)}),flush=True)
        val=evaluate(model,validation_data,camera_calibration=calibration,use_odometry_prior=use_odometry_prior)
        score = val['loss']
        element_thresholds = None
        if head is not None:
            if not graph_gradient:
                raise RuntimeError('No directed lane annotations reached the new head')
            graph_scores,road_scores = validate_graph(model,head,elements,thresholds,included,graph_batches,calibration,
                                                      device,use_odometry_prior)
            val['directed_lane_graph'] = graph_scores
            val['road_elements'] = road_scores
            score += .25 * graph_scores['loss']
            element_thresholds = road_scores['thresholds']
            if road_scores['macro_f1'] is not None:
                score += .20 * (1. - road_scores['macro_f1'])
        history.append({'epoch':epoch,'train':{key:value/len(train) for key,value in total.items()},'validation':val})
        print(json.dumps(history[-1]),flush=True)
        if score<best:
            best,best_epoch=score,epoch
            save(args.output/'policy.pt',model,elements,element_base,base,epoch,training,validation,head,graph_route_ids,
                 use_odometry_prior,element_thresholds=element_thresholds)
        report={'expert_routes':len(train_ids-set(item['route'] for item in training.routes[:len(args.legacy_train)])),
                'fitting_frames_per_epoch':len(sampler),'available_training_frames':len(train_data),
                'training_stride':sampler.stride,'validation_frames':len(validation_data.dataset),
                'coverage_complete':coverage['complete_coverage'],'heldout_route_ids':sorted(holdout),
                'train_route_ids':sorted(train_ids),'validation_route_ids':sorted(val_ids),
                'directed_graph_validation_routes':graph_route_ids,'directed_graph_gradient_norm':graph_gradient,
                'directed_graph_warmup_epochs':args.graph_warmup_epochs if head is not None else None,
                'odometry_proposal':use_odometry_prior,'noisy_calibration_hints':head is not None and calibration is not None,
                'best_epoch':best_epoch,'network_gradient_norms':running_gradients,'road_element_classes':included,
                'town15_element_label_inventory':target.inventory,
                'epochs':history}
        temporary=args.output/'report.tmp'
        temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        temporary.replace(args.output/'report.json')
        if epoch-best_epoch>=args.patience:
            break


if __name__=='__main__':
    main()
