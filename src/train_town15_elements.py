"""Train a twenty-class TemporalBEV element head on Town15 sensor recordings."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from bev_policy import camera_size, matches_sensor_rig
from bev_vector_recordings import temporal_pairs
from collect_semantic_sites import SEPARATION_M
from export_road_context import RoadContext
from semantic_vectors import STYLES
from town15_element_targets import ELEMENTS, GEOMETRIES, SHAPES, STYLED, Town15ElementTargets
from traffic_vectors import CELL, ORIGIN, SIZE, TrafficVectorHead, targets_for, traffic_loss
from train_bev import read_sensors
from train_bev_vectors import metrics
from train_joint_bev import SCREEN_MIN_PRECISION, SCREEN_MIN_RECALL, load_model


BATCH = 8
CUTS = (.02, .04, .06, .08, .10, .15, .20, .25, .30, .40, .50, .60, .70, .80, .90)


def record_targets(labels, centers):
    features, style_lookup = [], {}
    for item in labels:
        kind = item['kind']
        points = np.asarray(item['points'], dtype=np.float32)
        if item['geometry'] == 'Polygon':
            points = points[:-1]
        features.append((kind, points))
        style = item.get('style')
        if kind in STYLED and style in STYLES:
            row, col = np.clip(np.floor((points.mean(0)-ORIGIN)/CELL).astype(int), 0, np.array(SIZE)-1)
            style_lookup.setdefault((kind, row*SIZE[1]+col), STYLES.index(style))
    heat, cells, geometry = targets_for(features, centers, shapes=SHAPES)
    styles = np.asarray([[style_lookup.get((kind, int(cell)), -1) for cell in cells[index]]
                         for index, kind in enumerate(SHAPES)], dtype=np.int8)
    return heat, cells, geometry, styles


def style_loss(raw, cells, styles, included, *, shapes=SHAPES):
    losses = []
    for kind in STYLED:
        if kind not in included:
            continue
        index = tuple(shapes).index(kind)
        valid = styles[:, index] >= 0
        if valid.any():
            frames, _ = torch.where(valid)
            cell = cells[:, index][valid].long()
            logits = raw[kind][:, 1 + 2 * shapes[kind]:].flatten(2)[frames, :, cell]
            losses.append(F.cross_entropy(logits, styles[:, index][valid].long()))
    return sum(losses) / max(1, len(losses))


def read_route(directory, context, checkpoint):
    info = json.loads((directory/'manifest.json').read_text())
    if (info['status'] != 'complete' or info['map'].rsplit('/',1)[-1] != 'Town15'
            or info['map_sha256'] != context.map_sha256 or not matches_sensor_rig(info['calibration'], checkpoint)):
        raise ValueError(f'Incompatible Town15 route {directory}')
    rows = [json.loads(line) for line in (directory/'samples.jsonl').read_text().splitlines()]
    if len(rows) != info['samples'] or any(b['sim_time_s'] <= a['sim_time_s'] for a,b in zip(rows, rows[1:])):
        raise ValueError(f'Incomplete or unordered route {directory}')
    return info['calibration'], rows


@torch.no_grad()
def cache(selections, target, model, head, context, checkpoint, device, cache_directory=None, protected=None):
    offset = 0
    mapped = None
    chunks, references, counts = [], [], Counter()
    centers = head.centers.detach().cpu().numpy()
    capacity = sum(len(indices) for _, indices in selections)
    keep_reference = cache_directory is None
    for directory, indices in selections:
        rig, rows = read_route(directory, context, checkpoint)
        if protected is not None:
            actual = LineString([row['label_pose']['xyz_m'][:2] for row in rows])
            if actual.distance(protected) < SEPARATION_M:
                raise ValueError(f'Training route intersects the protected evaluation area: {directory}')
        pair, motion = temporal_pairs({'time':[row['sim_time_s'] for row in rows], 'rows':rows}, indices)
        for source in np.unique(pair):
            row = rows[int(source)]
            if any(abs(stamp-row['sim_time_s']) > .003 for stamp in row['capture_times_s'].values()):
                raise ValueError(f'Unaligned camera and LiDAR in {directory}/{row["frame"]}')
        unique = np.unique(pair)
        sensors = {int(index):read_sensors(directory, rows[index], rig, True, camera_size(checkpoint))
                   for index in unique}
        calibration = model.camera_parameters(rig)
        for start in range(0, len(indices), BATCH):
            end = start+BATCH
            pair_sensors = [[sensors[int(index)] for index in sample] for sample in pair[start:end]]
            rgb, lidar = (torch.from_numpy(np.stack([np.stack([item[channel] for item in sample])
                                                      for sample in pair_sensors])).to(device) for channel in (0,1))
            delta = torch.from_numpy(motion[start:end]).to(device)
            bev, detail = model.encode_bev(rgb, lidar, delta, return_detail=True, camera_calibration=calibration)
            batch_labels = [target.frame(rows[index]) for index in indices[start:end]]
            counts.update(item['kind'] for frame in batch_labels for item in frame)
            if keep_reference:
                references.extend(batch_labels)
            encoded = [record_targets(frame, centers) for frame in batch_labels]
            batch = (bev.cpu().half(), detail.cpu().half(),
                     *(torch.from_numpy(np.stack(x)) for x in zip(*encoded, strict=True)))
            if cache_directory is None:
                chunks.append(batch)
            else:
                arrays = [value.numpy() for value in batch]
                if mapped is None:
                    cache_directory.mkdir(parents=True, exist_ok=False)
                    mapped = [np.lib.format.open_memmap(cache_directory/f'{i}.npy', mode='w+', dtype=column.dtype,
                                                        shape=(capacity, *column.shape[1:])) for i,column in enumerate(arrays)]
                for destination, source in zip(mapped, arrays, strict=True):
                    destination[offset:offset+len(source)] = source
            offset += len(batch_labels)
        print(json.dumps({'cached_route':directory.name, 'frames':len(indices), 'progress':offset,
                          'split_total':capacity}), flush=True)
    if offset != capacity or not offset:
        raise ValueError('Invalid split size')
    if mapped is None:
        dataset = TensorDataset(*(torch.cat(group) for group in zip(*chunks, strict=True)))
    else:
        for column in mapped:
            column.flush()
        dataset = TensorDataset(*(torch.from_numpy(column) for column in mapped))
    return dataset, references, counts


def evaluate(head, split, kinds, device, thresholds=None):
    dataset, references, _ = split
    head.eval()
    predictions = []
    with torch.inference_mode():
        for shared, detail, *_ in DataLoader(dataset, batch_size=BATCH):
            output = head(detail.to(device,dtype=torch.float32), shared.to(device,dtype=torch.float32))
            minimum = thresholds or dict.fromkeys(kinds, min(CUTS))
            predictions.extend(head.decode(output, minimum))
    result, thresholds = metrics(predictions, references, thresholds, kinds=kinds, score_cuts=CUTS, match_m=.5,
                                 screen=(SCREEN_MIN_PRECISION, SCREEN_MIN_RECALL), style_kinds=STYLED)
    return result, thresholds


def route_lists(args):
    base = args.collection
    audit = json.loads((base/'town15-scale/expanded-validation/audit.json').read_text())
    validation = sorted({entry['site'] for entry in audit['frames']['validation']})
    test = json.loads(args.frozen_test.read_text())['site_frames']
    captured, total = [], 0
    for path in sorted((args.capture/'train').glob('*/manifest.json')):
        manifest = json.loads(path.read_text())
        if manifest['collision_events']:
            continue
        total += manifest['samples']
        captured.append((path.parent, list(range(0, manifest['samples'], args.train_stride))))
    if total < args.minimum_capture_frames:
        raise ValueError(f'{total} collision-free captures, expected {args.minimum_capture_frames}')
    train = captured if args.max_train_sites is None else captured[:args.max_train_sites]
    val = []
    for site in validation:
        directory = base/'validation'/site
        size = json.loads((directory/'manifest.json').read_text())['samples']
        val.append((directory, list(range(0,size,args.validation_stride))))
    held_out = []
    for site, spec in sorted(test.items()):
        directory = base/'test'/site
        rows = [json.loads(item) for item in (directory/'samples.jsonl').read_text().splitlines()]
        indices = list(range(0, len(rows), 3))
        if [rows[index]['frame'] for index in indices] != spec['frames']:
            raise ValueError(f'Town15 held-out frame list changed on {site}')
        held_out.append((directory, indices))
    if args.scenario_labels:
        for split, destination, stride in (('validation',val,args.validation_stride), ('test',held_out,1)):
            for manifest in sorted((args.capture/split).glob('*/manifest.json')):
                info = json.loads(manifest.read_text())
                if info['status'] == 'complete' and not info.get('collision_events'):
                    destination.append((manifest.parent, list(range(0,info['samples'],stride))))
    names = [{path.name for path,_ in group} for group in (train,val,held_out)]
    if any(a & b for i,a in enumerate(names) for b in names[i+1:]):
        raise ValueError('Training, validation and test routes must be disjoint')
    return total, train, val, held_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('collection', 'capture', 'map', 'checkpoint', 'frozen-test', 'output'):
        parser.add_argument('--'+arg, required=True, type=Path)
    parser.add_argument('--feature-cache', type=Path)
    parser.add_argument('--scenario-labels', type=Path)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    parser.add_argument('--threads', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--train-stride', type=int, default=1)
    parser.add_argument('--validation-stride', type=int, default=1)
    parser.add_argument('--max-train-sites', type=int)
    parser.add_argument('--minimum-capture-frames', type=int, default=100000)
    args = parser.parse_args()
    if min(args.epochs,args.patience,args.threads,args.train_stride,args.validation_stride) < 1:
        parser.error('Expected positive training settings')
    total, train_sites, val_sites, held_out = route_lists(args)
    if sum(len(indices) for _,indices in train_sites) > 10000 and args.feature_cache is None:
        parser.error('Large runs need a disk-backed feature cache')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(9130)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    context = RoadContext(args.map.read_text())
    additions = []
    if args.scenario_labels is not None:
        extension = json.loads(args.scenario_labels.read_text())
        if extension['map_sha256'] != context.map_sha256:
            raise ValueError('Scenario labels must come from the recorded Town15 map')
        additions = extension['elements']
    target = Town15ElementTargets(context, additions)
    split_plan = json.loads((args.collection/'sites.json').read_text())
    if split_plan['map_sha256'] != context.map_sha256:
        raise ValueError('The frozen spatial split belongs to another map')
    protected_paths = [LineString([point[:2] for point in entry['path']])
                       for entry in split_plan['sites'] if entry['split'] != 'train']
    for directory,_ in (*val_sites,*held_out):
        if directory.is_relative_to(args.capture):
            _, rows = read_route(directory,context,checkpoint)
            protected_paths.append(LineString([row['label_pose']['xyz_m'][:2] for row in rows]))
    protected = unary_union(protected_paths)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = load_model(checkpoint).to(device).requires_grad_(False).eval()
    model.image.cpu_bf16 = device.type == 'cpu'
    head = TrafficVectorHead(True, True, shapes=SHAPES, geometries=GEOMETRIES, style_kinds=STYLED).to(device)
    legacy = checkpoint['traffic_vectors']['heads'][0]['state_dict']
    weights = {name:value for name,value in legacy.items()
               if name in head.state_dict() and head.state_dict()[name].shape == value.shape}
    for previous, current in (('traffic_light','traffic_control_signal'), ('stop_marking','stop_slow_marking')):
        for part in ('weight','bias'):
            weights[f'outputs.{current}.{part}'] = legacy[f'outputs.{previous}.{part}']
    head.load_state_dict(weights, strict=False)
    train, _, coverage = cache(train_sites,target,model,head,context,checkpoint,device,args.feature_cache,protected)
    validation = cache(val_sites,target,model,head,context,checkpoint,device)
    included = tuple(kind for kind in SHAPES if coverage[kind])
    calibrated = tuple(kind for kind in included if validation[2][kind])
    if not calibrated:
        raise ValueError('No element class has independent training and validation evidence')
    print(json.dumps({'training_classes':included,'native_inventory':target.inventory,'training_labels':coverage}),flush=True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0003, weight_decay=.0002)
    loader = DataLoader(train,batch_size=32,shuffle=True)
    history, best, stale, thresholds = [], -1., 0, None
    for epoch in range(1,args.epochs+1):
        head.train()
        running = 0.
        for shared, detail, heat, cells, geometry, styles in loader:
            shared, detail = (column.to(device,dtype=torch.float32) for column in (shared,detail))
            heat, cells, geometry, styles = (column.to(device) for column in (heat,cells,geometry,styles))
            optimizer.zero_grad(set_to_none=True)
            output = head(detail,shared)
            loss = traffic_loss(output,heat,cells,geometry,included,shapes=SHAPES,geometries=GEOMETRIES,
                                geometry_aware=True,balance_confidence=True)
            loss = loss + .3*style_loss(output,cells,styles,included)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite road element loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),5.)
            optimizer.step()
            running += float(loss.detach())
        scores, cuts = evaluate(head,validation,included,device)
        ranking = sum(scores[kind]['f1'] for kind in calibrated)/len(calibrated)
        print(json.dumps({'epoch':epoch,'loss':running/len(loader),'validation_f1':ranking}),flush=True)
        history.append({'epoch':epoch,'validation':scores,'thresholds':cuts})
        if ranking > best:
            best, best_epoch, thresholds, stale = ranking, epoch, cuts, 0
            temporary = args.output/'elements.tmp'
            torch.save({'state_dict':head.state_dict(),'thresholds':thresholds,'shapes':SHAPES,
                        'geometries':GEOMETRIES,'style_kinds':STYLED,'temporal':True,'shared_bev':True}, temporary)
            temporary.replace(args.output/'elements.pt')
        else:
            stale += 1
            if stale >= args.patience:
                break
    head.load_state_dict(torch.load(args.output/'elements.pt',map_location=device,weights_only=True)['state_dict'])
    test = cache(held_out,target,model,head,context,checkpoint,device)
    tested, _ = evaluate(head,test,included,device,thresholds)
    selected_validation = history[best_epoch-1]['validation']
    report = {'captured_frames':total,'train_frames':len(train),'validation_frames':len(validation[0]),
              'held_out_frames':len(test[0]),'best_epoch':best_epoch,'history':history,
              'gate':{'distance_m':.5,'precision':SCREEN_MIN_PRECISION,'recall':SCREEN_MIN_RECALL},'elements':{}}
    for kind, element in ELEMENTS.items():
        val_score, test_score = selected_validation.get(kind), tested.get(kind)
        passed = bool(val_score and test_score and all(score['targets'] and score['precision']>=SCREEN_MIN_PRECISION
                      and score['recall']>=SCREEN_MIN_RECALL for score in (val_score,test_score)))
        if not coverage[kind]:
            status = 'missing_training_examples'
        elif not validation[2][kind] or not test[2][kind]:
            status = 'missing_held_out_examples'
        else:
            status = 'passed' if passed else 'below_threshold'
        report['elements'][kind] = {'english':element.en,'chinese':element.zh,'geometry':element.geometry,
                  'native_labels':target.inventory[kind],'train_labels':coverage[kind],
                  'validation_labels':validation[2][kind],'test_labels':test[2][kind],
                  'validation':val_score,'test':test_score,'status':status,'passed':passed}
    report['all_passed'] = all(result['passed'] for result in report['elements'].values())
    with (args.output/'report.json').open('x') as output:
        json.dump(report,output,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({'all_passed':report['all_passed'], 'coverage':{
        kind:element['status'] for kind,element in report['elements'].items()}}),flush=True)


if __name__ == '__main__':
    main()
