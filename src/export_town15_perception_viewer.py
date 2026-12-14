"""Run the TrafficVectorHead on the Town15 training replay and pair it with RGB frames."""

import argparse
from collections import Counter
import json
from pathlib import Path
from shutil import copyfile

from PIL import Image
from shapely.geometry import LineString, Point, Polygon, box
import torch

from bev_policy import X_RANGE, Y_RANGE
from export_town15_training_camera_viewer import CameraOverlay
from town15_element_targets import ELEMENTS, STYLED
from traffic_vectors import TrafficVectorHead
from train_bev_vectors import metrics
from train_joint_bev import load_model
from train_town15_full_fit import CachedFrames, RecordedImages, batches, fused_batch, replay_indices, summarize_classes


def projected_records(elements, overlay, image_size):
    image_bounds = box(0, 0, *image_size)
    for item in elements:
        geometry = item['geometry']
        points = item['points']
        camera_paths, extent = [], 0.
        for path in overlay.project(points, geometry):
            if geometry == 'Point':
                footprint = Point(path[0]).intersection(image_bounds)
                size = float(not footprint.is_empty)
            elif geometry == 'Polygon':
                footprint = Polygon(path).buffer(0).intersection(image_bounds)
                size = footprint.area
            else:
                footprint = LineString(path).intersection(image_bounds)
                size = footprint.length
            if size > 0:
                camera_paths.append(path)
                extent += size
        item = {key: item[key] for key in ('kind', 'geometry', 'points', 'style', 'score') if key in item}
        yield {**item, 'camera_paths': camera_paths}, extent


@torch.inference_mode()
def export(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    dataset = CachedFrames(args.cache)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    report = json.loads(args.checkpoint.with_name('report.json').read_text())
    if not report['training_only'] or report['routes'] != dataset.manifest['routes']:
        raise ValueError('The checkpoint and the training replay use different Town15 splits')
    traffic = checkpoint['traffic_vectors']
    head = TrafficVectorHead.from_checkpoint(traffic['heads'][0]).to(args.device).eval()
    if not set(dataset.kinds) <= (head.shapes.keys() & traffic['thresholds'].keys()):
        raise ValueError('Expected a trained head and checkpoint thresholds for the complete labeled taxonomy')
    thresholds = {kind: traffic['thresholds'][kind] for kind in dataset.kinds}
    policy = load_model(checkpoint).to(args.device).eval()
    before = None
    if args.baseline is not None:
        before = torch.load(args.baseline, map_location='cpu', weights_only=True)
        if before['state_dict'].keys() != checkpoint['state_dict'].keys() or any(
                not torch.equal(weight, checkpoint['state_dict'][key]) for key, weight in before['state_dict'].items()):
            raise ValueError('Paired export requires both heads to share the same encoder')
        before_report = json.loads(args.baseline.with_name('report.json').read_text())
        before_traffic = before['traffic_vectors']
        before_head = TrafficVectorHead.from_checkpoint(before_traffic['heads'][0]).to(args.device).eval()
        before_thresholds = {kind:before_traffic['thresholds'][kind] for kind in dataset.kinds}
    recorded = RecordedImages(dataset, checkpoint, args)
    source = recorded.recordings
    frame_ids = replay_indices(dataset, args.checkpoint.with_name('viewer-frames.jsonl'))

    args.output.mkdir()
    (args.output / 'images').mkdir()
    frames, examples = [], {}
    camera_totals, bev_totals = Counter(), Counter()
    paired_predictions, all_references = ([], []), []
    x_min, x_max = X_RANGE
    y_min, y_max = Y_RANGE
    with dataset.reference_path.open('rb') as stream:
        for indices, batch in batches(dataset, frame_ids, args, policy, recorded if args.raw else None):
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
                shared, detail = fused_batch(policy, batch, checkpoint['use_odometry_prior'])
                current_output = head(detail, shared)
                baseline_output = before_head(detail, shared) if before is not None else None
            predictions = head.decode({kind:current_output[kind].float() for kind in thresholds}, thresholds)
            references = dataset.references(indices, stream)
            previous = (before_head.decode({kind:baseline_output[kind].float() for kind in before_thresholds}, before_thresholds)
                        if before is not None else [[] for _ in indices])
            if before is not None:
                paired_predictions[0].extend(previous)
                paired_predictions[1].extend(predictions)
                all_references.extend(references)
            for index, detected, baseline, reference in zip(indices, predictions, previous, references, strict=True):
                episode, row_index = source.indices[index]
                capture = source.episodes[episode]
                row = capture['rows'][row_index]
                rig = source.calibration
                original = capture['directory'] / row['files']['front']
                with Image.open(original) as image:
                    image_size = image.size
                    image.verify()
                if image_size != tuple(int(rig['front']['attributes'][f'image_size_{axis}']) for axis in 'xy'):
                    raise ValueError(f'Unexpected native front camera dimensions in frame {row["frame"]}')

                name = f'images/{len(frames):03}.jpg'
                copyfile(original, args.output / name)
                overlay = CameraOverlay.from_recording(row, rig, capture['directory'])
                observations = []
                for item, extent in projected_records(detected, overlay, image_size):
                    observations.append(item)
                    kind = item['kind']
                    bev_totals[kind] += 1
                    if extent:
                        camera_totals[kind] += 1
                        if extent > examples.get(kind, (0., 0))[0]:
                            examples[kind] = (extent, len(frames))
                    for x, y in item['points']:
                        x_min, x_max = min(x_min, x), max(x_max, x)
                        y_min, y_max = min(y_min, y), max(y_max, y)

                frames.append({'frame': row['frame'], 'sim_time_s': row['sim_time_s'],
                               'route': source.routes[episode]['route'], 'image': name, 'size': image_size,
                               'baseline_elements': [item for item, _ in projected_records(baseline, overlay, image_size)],
                               'road_elements': observations, 'reference': [item for item, _ in projected_records(
                                   (item for item in reference if item['kind'] in thresholds), overlay, image_size)]})
            if len(frames) % 32 == 0:
                print(f'Exported {len(frames)} / {len(frame_ids)} synchronized frames', flush=True)
    initial = max(range(len(frames)), key=lambda i: len({item['kind'] for item in frames[i]['road_elements']
                                                        if item['camera_paths']}))
    payload = {'model': 'TemporalBEV', 'head': type(head).__name__,
               'map_epoch': report.get('map_epoch', report['selected_epoch']),
               'coordinate_frame': 'ego_heading_x_forward_y_right_m', 'bev_bounds': [x_min, x_max, y_min, y_max],
               'classes': {kind: ELEMENTS[kind].zh for kind in dataset.kinds}, 'thresholds': thresholds,
               'front_examples': {kind: index for kind, (_, index) in examples.items()}, 'initial': initial,
               'frames': frames}
    if before is not None:
        payload['baseline_epoch'] = before_report.get('map_epoch', before_report['selected_epoch'])
        payload['map_scores'] = {stage:summarize_classes(metrics(predictions, all_references, cutoffs, kinds=dataset.kinds,
                                                                 match_m=.5, style_kinds=STYLED)[0])
                                 for stage, predictions, cutoffs in zip(('before','after'), paired_predictions,
                                                                        (before_thresholds, thresholds), strict=True)}
        (args.output / 'comparison.json').write_text(json.dumps(payload['map_scores'], indent=2, allow_nan=False))
    (args.output / 'replay.json').write_text(json.dumps(payload, separators=(',', ':'), ensure_ascii=False, allow_nan=False))
    copyfile(Path(__file__).with_name('town15_perception_viewer.html'), args.output / 'index.html')
    print(json.dumps({'frames': len(frames), 'raw_encoder': args.raw, 'head': type(head).__name__,
                      'map_epoch': payload['map_epoch'], 'bev_detections': bev_totals,
                      'front_projections': camera_totals}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'cache', 'recordings', 'training-report', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--legacy-recordings', type=Path, nargs='*', default=[])
    parser.add_argument('--raw', action='store_true', help='Re-run the spatial encoder on the raw recording')
    parser.add_argument('--baseline', type=Path, help='Overlay a second traffic head on the same sensors and BEV features')
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.set_defaults(workers=0)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Use a positive batch size')
    export(args)
