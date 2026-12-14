"""Score two traffic heads against the same unopened Town15 recordings."""

import argparse
from base64 import b64encode
from collections import Counter
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from bev_policy import X_RANGE, Y_RANGE, camera_size, matches_sensor_rig
from bev_vector_recordings import temporal_pairs
from audit_town15_element_collection import read_frozen_test
from crosswalk_image_head import camera_mask_overlay
from diagnose_town15_crosswalk_misses import geometry_counts
from export_road_context import RoadContext
from export_town15_perception_viewer import projected_records
from export_town15_training_camera_viewer import CameraOverlay
from grounded_traffic import GroundProjection, GroundedTrafficHead, PaintAnchorRanker, estimate_surface
from refine_town15_perception import score
from score_town15_painted_stops import paint_reference, score_frame, summarize
from town15_element_targets import ELEMENTS, Town15ElementTargets
from town15_fit_cache import atomic_json
from traffic_vectors import TrafficVectorHead
from train_bev import read_sensors
from train_joint_bev import load_model
from train_town15_elements import read_route
from train_town15_full_fit import CUTS


@torch.inference_mode()
def compare(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    before, after = (torch.load(path, map_location='cpu', weights_only=True) for path in (args.before, args.after))
    same_backbone = before['state_dict'].keys() == after['state_dict'].keys() and all(
        torch.equal(tensor, after['state_dict'][key]) for key, tensor in before['state_dict'].items())
    if not same_backbone and not args.separate_backbones:
        raise ValueError('Use --separate-backbones to evaluate a change to the backbone or temporal fusion')
    if not same_backbone and (camera_size(before) != camera_size(after) or args.grounded or args.baseline_grounded or args.arrow_ranker
                             or args.baseline_arrow_ranker):
        raise ValueError('Separate-backbone comparison expects matching camera sizes and native traffic heads')
    known_training = set(before['trained_routes']) | set(after['trained_routes'])
    reports = [json.loads(path.with_name('report.json').read_text()) for path in (args.before, args.after)]
    supported = reports[1].get('thresholds') or reports[1]['all_training_frames']['map']['classes']
    kinds = tuple(supported)
    policies = (before,) if same_backbone else (before, after)
    models = [load_model(policy).eval().to(args.device) for policy in policies]
    heads = [TrafficVectorHead.from_checkpoint(policy['traffic_vectors']['heads'][0]).eval().to(args.device)
             for policy in (before, after)]
    cuts = [{kind:policy['traffic_vectors']['thresholds'][kind] for kind in kinds} for policy in (before, after)]
    decode_cuts = [dict.fromkeys(kinds, min(CUTS))] * len(cuts) if args.ranking_diagnostic else cuts
    grounded = {}
    grounded_records = {}
    for index, path in enumerate((args.baseline_grounded, args.grounded)):
        if path is None:
            continue
        record = torch.load(path, map_location='cpu', weights_only=True)
        head = GroundedTrafficHead.from_checkpoint(record).to(args.device).eval()
        selected_kinds = tuple((args.grounded_kinds if index == 1 else None) or head.kinds)
        if not set(selected_kinds) <= (set(head.kinds) & set(kinds)):
            raise ValueError('The grounded branch does not support one of the requested classes')
        cuts[index].update({kind: record['thresholds'][kind] for kind in selected_kinds})
        known_training.update(record.get('trained_routes', ()))
        grounded[index] = head, selected_kinds
        grounded_records[index] = record
    rankers = {}
    ranker_settings = {}
    for index, path in enumerate((args.baseline_arrow_ranker,args.arrow_ranker)):
        if path is not None:
            record = torch.load(path,map_location='cpu',weights_only=True)
            rankers[index] = PaintAnchorRanker.from_checkpoint(record).to(args.device).eval()
            ranker_settings[index] = {'epoch':record['epoch'],'threshold':record['threshold']}
            cuts[index]['direction_arrow'] = record['threshold']
    if len(rankers) == 2 and not args.ranking_diagnostic:
        decode_cuts = [cut.copy() for cut in cuts]
        decode_cuts[1]['direction_arrow'] = min(cut['direction_arrow'] for cut in cuts)
    if args.crosswalk_geometry_audit and any(index not in grounded or 'crosswalk' not in grounded[index][1]
                                             for index in (0, 1)):
        raise ValueError('The geometry audit requires both sensor-anchored crosswalk heads')
    crosswalk_geometry = {}
    context = RoadContext(args.map.read_text())
    if any(record.get('map_sha256', context.map_sha256) != context.map_sha256 for record in grounded_records.values()):
        raise ValueError('A paint head belongs to a different map release')
    if args.heldout_lock:
        lock = json.loads(args.heldout_lock.read_text())
        if context.map_sha256 != lock['map_sha256']:
            raise ValueError('The test lock must use this Town15 release')
        read_frozen_test(args.recordings, lock)
    paint_review = json.loads(args.paint_review.read_text()) if args.paint_review else None
    if paint_review and not paint_review['observations']:
        raise ValueError('The painted stop-line test requires at least one manual camera annotation')
    painted = {(item['route'], item['frame']): item['pixels'] for item in paint_review['observations']} if paint_review else {}
    scoring_kinds = tuple(kind for kind in kinds if kind != 'stop_line' or not paint_review)
    paint_frames, site_scores = [], {}
    cover = json.loads(args.coverage.read_text()) if args.coverage else None
    target = Town15ElementTargets(context, coverage=cover)
    all_predictions, all_references = ([], []), []
    routes = []
    viewer_frames, examples = [], {}
    if args.viewer:
        args.viewer.mkdir()
        (args.viewer/'images').mkdir()
    for directory in sorted(args.recordings.glob('*/manifest.json')):
        info = json.loads(directory.read_text())
        route = info['route']['id']
        if route in known_training or (not args.driving and info['site']['split'] != 'test'):
            raise ValueError(f'Expected an independently recorded test site, got {route}')
        directory = directory.parent
        rig, rows = read_route(directory, context, before)
        if not matches_sensor_rig(rig, after):
            raise ValueError(f'Candidate model has an incompatible sensor rig for {directory}')
        pairs, motion = temporal_pairs({'time':[row['sim_time_s'] for row in rows], 'rows':rows}, np.arange(len(rows)))
        calibration = [model.camera_parameters(rig) for model in models]
        if grounded or rankers:
            projection = GroundProjection(rig).to(args.device)
            surfaces = np.stack([estimate_surface(np.load(directory/row['files']['lidar'],allow_pickle=False),
                                                 rig['lidar'])[0] for row in rows])
        all_rgb, all_lidar = zip(*(read_sensors(directory, row, rig, True, camera_size(before)) for row in rows), strict=True)
        observations = [np.stack(all_rgb), np.stack(all_lidar)]
        predictions = ([], [])
        raw_crosswalk = ([], [])
        camera_masks = []
        for start in range(0, len(rows), args.batch_size):
            block = pairs[start:start+args.batch_size]
            rgb, lidar = (torch.from_numpy(value[block]).to(args.device) for value in observations)
            delta = torch.from_numpy(motion[start:start+len(block)]).to(args.device)
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
                scene = [model.encode_bev(rgb, lidar, delta, return_detail=True, camera_calibration=hint,
                                         use_odometry_prior=policy.get('use_odometry_prior', False))
                         for model, hint, policy in zip(models, calibration, policies, strict=True)]
                outputs = [head(detail, shared) for head, (shared, detail) in zip(
                    heads, scene * len(heads) if same_backbone else scene, strict=True)]
            decoded = [head.decode({kind:output[kind].float() for kind in kinds}, cutoff)
                       for head, output, cutoff in zip(heads,outputs,decode_cuts,strict=True)]
            if grounded or rankers:
                surface = torch.from_numpy(surfaces[start:start+len(block)]).to(args.device)
                evidence = projection(rgb[:,1], surface)
            for index, (head, selected_kinds) in grounded.items():
                with torch.autocast(args.device,dtype=torch.bfloat16,enabled=args.device=='cuda'):
                    adapted = evidence
                    if head.camera_crosswalk is not None:
                        cues, probability = head.camera_features(rgb[:, 1], surface, projection)
                        adapted = torch.cat((evidence, cues), dim=1)
                        if index == 1 and args.viewer:
                            camera_masks.extend(camera_mask_overlay(plane) for plane in probability[:, 0, 0].cpu().numpy())
                    output = head(adapted,scene[0][0])
                if index == 1 and args.geometry_from_baseline:
                    output = {kind:torch.cat((output[kind][:,:1],outputs[0][kind][:,1:]),dim=1)
                              for kind in selected_kinds}
                if args.crosswalk_geometry_audit:
                    raw_crosswalk[index].extend(output['crosswalk'].float().cpu().numpy())
                native = head.vectors.decode({kind:output[kind].float() for kind in selected_kinds},
                                             {kind:decode_cuts[index][kind] for kind in selected_kinds})
                for frame, measured in enumerate(native):
                    decoded[index][frame] = [item for item in decoded[index][frame]
                                             if item['kind'] not in selected_kinds] + measured
            for index, ranker in rankers.items():
                kind = 'direction_arrow'
                raw = ranker.proposals(evidence, outputs[0][kind])
                ranked = heads[0].decode({kind:raw}, {kind:decode_cuts[index][kind]})
                for frame, detected in enumerate(ranked):
                    decoded[index][frame] = [item for item in decoded[index][frame] if item['kind'] != kind] + detected
            for collected, result in zip(predictions, decoded, strict=True):
                collected.extend(result)
        references = [target.frame(row) for row in rows]
        if args.crosswalk_geometry_audit:
            crosswalk_refs = [[item for item in frame if item['kind'] == 'crosswalk'] for frame in references]
            crosswalk_geometry[route] = {}
            for key, head_output in zip(('before', 'after'), raw_crosswalk, strict=True):
                totals, distances = Counter(), []
                for value, frame in zip(head_output, crosswalk_refs, strict=True):
                    counts, errors = geometry_counts(value, frame)
                    totals.update(counts)
                    distances.extend(errors)
                crosswalk_geometry[route][key] = {**totals,
                    'median_nearby_error_m': float(np.median(distances)) if distances else None}
        if paint_review:
            references = [[item for item in frame if item['kind'] != 'stop_line'] for frame in references]
        if args.viewer or paint_review:
            size = tuple(int(rig['front']['attributes'][f'image_size_{axis}']) for axis in ('x','y'))
            for index, (row, labels, baseline_vectors, candidate_vectors) in enumerate(zip(rows,references,*predictions,strict=True)):
                pixels = painted.get((route, row['frame']))
                if not args.viewer and pixels is None:
                    continue
                camera = CameraOverlay.from_recording(row,rig,directory)
                filtered = [[item for item in vectors if item['score'] >= cutoff[item['kind']]]
                            for vectors, cutoff in zip((baseline_vectors,candidate_vectors),cuts,strict=True)]
                overlays = [list(projected_records((item for item in group if item['kind'] in kinds),camera,size))
                            for group in (labels,*filtered)]
                if pixels is not None:
                    projected = paint_reference(pixels, camera, size)
                    overlays[0].append((projected, float(np.linalg.norm(np.subtract(*pixels)))))
                    paint_frames.append({'route': route, 'frame': row['frame'],
                                         **{name: score_frame(pixels, [item for item, _ in overlay],
                                                              paint_review['region_margin_px'], paint_review['pixel_tolerance'])
                                            for name, overlay in zip(('before', 'after'), overlays[1:], strict=True)}})
                if not args.viewer:
                    continue
                image = f'images/{len(viewer_frames):04d}.jpg'
                copyfile(directory/row['files']['front'],args.viewer/image)
                for overlay in (overlays[0],overlays[2]):
                    for item, extent in overlay:
                        if extent > examples.get(item['kind'],(0.,0))[0]:
                            examples[item['kind']] = extent,len(viewer_frames)
                viewer_frames.append({'frame':row['frame'],'sim_time_s':row['sim_time_s'],'route':route,'image':image,'size':size,
                                      **({'paint_reviewed': pixels is not None} if paint_review else {}),
                                      **({'camera_mask': camera_masks[index]} if camera_masks else {}),
                                      **{name:[item for item,_ in overlay] for name,overlay in zip(
                                          ('reference','baseline_elements','road_elements'),overlays,strict=True)}})
        for destination, source in zip(all_predictions, predictions, strict=True):
            destination.extend(source)
        all_references.extend(references)
        routes.append({'route':route, 'frames':len(rows)})
        if paint_review:
            if any(item['kind'] in scoring_kinds for frame in references for item in frame):
                site_scores[route] = {name: score(vectors, references, scoring_kinds, cutoff)[0]
                                      for name, vectors, cutoff in zip(('before', 'after'), predictions, cuts, strict=True)}
            else:
                site_scores[route] = None
        print(json.dumps(routes[-1]), flush=True)
    if not routes:
        raise ValueError('No independent Town15 test recordings found')
    scores = {name:score(predictions, all_references, scoring_kinds, cutoff)[0]
              for name, predictions, cutoff in zip(('before', 'after'), all_predictions, cuts, strict=True)}
    result = {'dataset':'Town15 driven test routes' if args.driving else 'Town15 fixed test sites',
              'frames':len(all_references), 'routes':routes, 'match_m':.5,
              'enforced_training_route_exclusion':True, 'shared_backbone':same_backbone, **scores}
    if 0 in grounded:
        result['baseline_grounded_classes'] = list(grounded[0][1])
    if 1 in grounded:
        result['grounded_classes'] = list(grounded[1][1])
        result['geometry_from_baseline'] = args.geometry_from_baseline
    if args.heldout_lock:
        if {route['route']: route['frames'] for route in routes} != {
                name: item['frames'] for name, item in lock['sites'].items()}:
            raise ValueError('The comparison must use every frame of the six frozen sites')
        result['frozen_site_hashes_verified'] = True
    if args.crosswalk_geometry_audit:
        result['crosswalk_geometry_audit'] = crosswalk_geometry
    if paint_review:
        if len(paint_frames) != len(painted):
            raise ValueError('A reviewed paint annotation did not match a test frame')
        result['per_site'] = site_scores
        result['painted_stop_line'] = {
            'scope': 'reviewed front camera regions only', 'pixel_tolerance': paint_review['pixel_tolerance'],
            'frames': paint_frames, 'unscored': paint_review.get('unscored', []), **summarize(paint_frames)}
        result['checkpoints'] = {'baseline': str(args.before), 'candidate_paint_head': str(args.grounded),
                                 'candidate_paint_epoch': next(grounded_records[1][field] for field in (
                                     'crosswalk_quality_epoch', 'crosswalk_camera_epoch', 'crosswalk_geometry_epoch',
                                     'crosswalk_negative_epoch', 'epoch') if field in grounded_records[1]),
                                 **({'baseline_paint_head': str(args.baseline_grounded)} if 0 in grounded else {})}
    if 0 in ranker_settings:
        result['baseline_arrow_ranker'] = ranker_settings[0]
    if 1 in ranker_settings:
        result['arrow_ranker'] = ranker_settings[1]
    if len(rankers) == 2:
        kind = 'direction_arrow'
        result['arrow_at_baseline_threshold'] = {
            'threshold':cuts[0][kind],
            **{name:score(predictions,all_references,(kind,),{kind:cuts[0][kind]})[0]['classes'][kind]
               for name,predictions in zip(('before','after'),all_predictions,strict=True)}}
    if args.ranking_diagnostic:
        result['score_sweep_diagnostic'] = {name:score(predictions, all_references, scoring_kinds)
                                            for name, predictions in zip(('before','after'), all_predictions, strict=True)}
    atomic_json(args.output, result)
    if args.viewer:
        epoch = reports[0].get('map_epoch',reports[0]['selected_epoch'])
        original = examples.get('stop_line' if paint_review else 'direction_arrow',(0,0))[1]
        if paint_review:
            original = next(index for index, frame in enumerate(viewer_frames)
                            if frame['route'] == paint_frames[len(paint_frames)//2]['route']
                            and frame['frame'] == paint_frames[len(paint_frames)//2]['frame'])
        if args.baseline_grounded:
            original = examples.get('crosswalk', (0., original))[1]
        replay = {'model':'TemporalBEV',
            'map_epoch':epoch if same_backbone else after['epoch'],'baseline_epoch':epoch,
            'split_label':'Town15 独立实驾' if args.driving else 'Town15 独立点位','initial':original,
            'bev_bounds':[X_RANGE[0]-1,X_RANGE[1]+1,Y_RANGE[0]-1,Y_RANGE[1]+1], 'map_scores':scores,
            'ranker_epochs': {name:ranker_settings[index]['epoch'] for index,name in enumerate(('before','after'))
                              if index in ranker_settings},
            'classes':{kind:ELEMENTS[kind].zh for kind in kinds},
            'front_examples':{kind:index for kind,(_,index) in examples.items()},'frames':viewer_frames}
        if paint_review:
            replay['paint_protocol'] = {name: result['painted_stop_line'][name] for name in ('before', 'after', 'pixel_tolerance')}
        if args.baseline_grounded:
            replay['initial_classes'] = ['crosswalk']
            replay['show_previous'] = True
        if any('camera_mask' in frame for frame in viewer_frames):
            replay['show_camera_mask'] = True
        atomic_json(args.viewer/'replay.json', replay)
        template = Path(__file__).with_name('town15_perception_viewer.html')
        copyfile(template,args.viewer/'index.html')
        if args.standalone_viewer:
            for frame in viewer_frames:
                image = (args.viewer / frame['image']).read_bytes()
                frame['image'] = 'data:image/jpeg;base64,' + b64encode(image).decode('ascii')
            serialized = json.dumps(replay, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
            base = template.read_text()
            payload = f'<script id="embedded-replay" type="application/json">{serialized}</script>'
            args.standalone_viewer.write_text(base.replace('<script>\n', payload + '\n<script>\n', 1))
    print(json.dumps({k:v['macro_f1'] for k,v in scores.items()}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('before', 'after', 'recordings', 'map', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--coverage', type=Path)
    parser.add_argument('--heldout-lock', type=Path, help='Verify exact test site manifests and sample hashes')
    parser.add_argument('--paint-review', type=Path, help='Score reviewed camera paint separately from map targets')
    parser.add_argument('--grounded', type=Path, help='Evaluate a trained sensor-anchored traffic branch')
    parser.add_argument('--baseline-grounded', type=Path, help='Use the specified sensor-anchored branch for the baseline')
    parser.add_argument('--grounded-kinds', nargs='+', help='Override only these road paint classes')
    parser.add_argument('--arrow-ranker', type=Path, help='Use candidate scores trained against hard negatives')
    parser.add_argument('--baseline-arrow-ranker', type=Path, help='Use a separate arrow ranker for the baseline')
    parser.add_argument('--geometry-from-baseline', action='store_true',
                        help='Use sensor-anchored ranking with the baseline vector regression')
    parser.add_argument('--viewer', type=Path, help='Export the two heads beside the original camera frames')
    parser.add_argument('--standalone-viewer', type=Path, help='Package the replay and images in one HTML file')
    parser.add_argument('--driving', action='store_true', help='Read recorded BehaviorAgent drives on excluded routes')
    parser.add_argument('--separate-backbones', action='store_true', help='Run both models when their backbone weights differ')
    parser.add_argument('--ranking-diagnostic', action='store_true',
                        help='Measure score-sweep upper bounds without modifying either checkpoint')
    parser.add_argument('--crosswalk-geometry-audit', action='store_true', help='Score raw crosswalk geometry before filtering')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1 or args.output.exists():
        parser.error('Expected a positive batch size and a new report path')
    if args.paint_review and (not args.grounded or not args.heldout_lock):
        parser.error('Reviewed paint comparison needs a candidate paint head and the frozen test lock')
    if args.standalone_viewer and (not args.viewer or args.standalone_viewer.exists()):
        parser.error('Standalone export needs a replay directory and a new HTML path')
    compare(args)
