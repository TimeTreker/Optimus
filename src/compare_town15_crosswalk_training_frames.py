"""Replay the same 129 training frames with two crosswalk heads."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from audit_town15_crosswalk_predictions import crosswalk_decode, project_frame
from bev_policy import CAMERAS
from crosswalk_image_head import camera_mask_overlay
from export_town15_training_camera_viewer import CameraOverlay
from grounded_traffic import GroundProjection, GroundedTrafficHead, estimate_surface
from prepare_town15_crosswalk_negatives import embedded_replay, transform_xy
from refine_town15_perception import score
from town15_fit_cache import atomic_json
from train_town15_crosswalk_negatives import KIND, in_mask, inputs
from train_bev import read_camera_images
from train_town15_reviewed_perception import blocks, feature_batch


def summary(frames):
    result = {'frames': len(frames), 'negative_reference_frames': sum(bool(row['negative_regions']) for row in frames)}
    references = [row['reference'] for row in frames]
    for name in ('baseline_elements', 'road_elements'):
        proposals = [row[name] for row in frames]
        local = [[item for item in row if item['inside_review'] or item['verified_negative']] for row in proposals]
        metrics = score(local, references, (KIND,), thresholds={KIND: 0.})[0]['classes'][KIND]
        result[name] = {'detections': sum(map(len, proposals)),
                        'detections_in_verified_negative_regions': sum(item['verified_negative'] for row in proposals for item in row),
                        'evidence_frame_negative_detections': sum(item['direct_negative'] for row in proposals for item in row),
                        'reviewed_scope': metrics}
    return result


def guided_ground(model, ground, frames, captures, rows, rigs, *, masks=False):
    if model.camera_crosswalk is None:
        return ground
    cues = []
    projections = {}
    for frame in frames:
        route = frame['route']
        directory = captures / route
        rig = rigs[route]
        _, row = rows[route, frame['frame']]
        if route not in projections:
            projections[route] = GroundProjection(rig)
        images = torch.from_numpy(read_camera_images(directory, row, tuple(frame['size'])))[None]
        cloud = np.load(directory / row['files']['lidar'], allow_pickle=False)
        plane = torch.from_numpy(estimate_surface(cloud, rig['lidar'])[0])[None]
        evidence, probability = model.camera_features(images, plane, projections[route])
        cues.append(evidence)
        if masks:
            frame['camera_masks'] = {camera: camera_mask_overlay(mask[0].numpy()) for camera, mask in
                                     zip(CAMERAS, probability[0], strict=True)}
    return torch.cat((ground, torch.cat(cues)), dim=1)


@torch.inference_mode()
def compare(args):
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    old, new = (torch.load(path, map_location='cpu', weights_only=True) for path in (args.source, args.candidate))
    models = [GroundedTrafficHead.from_checkpoint(checkpoint).eval() for checkpoint in (old, new)]
    data = inputs(args, old)
    frames = embedded_replay(args.reference_replay)['frames']
    if len(frames) != 129 or sum(row['selection'] == 'systematic' for row in frames) != 104:
        raise ValueError('Expected the exact 129 frames of the published training comparison')
    manifest = json.loads((args.features / 'manifest.json').read_text())
    rows, rigs, observed = {}, {}, defaultdict(list)
    for route in manifest['routes']:
        key = route['route']
        folder = args.collection / 'captures/train' / key
        rigs[key] = json.loads((folder / 'manifest.json').read_text())['calibration']
        for index, row in enumerate(map(json.loads, (folder / 'samples.jsonl').read_text().splitlines())):
            rows[key, row['frame']] = route['start'] + index, row
    for item in data.metadata['review_regions']:
        observed[item['route'], item['frame']].append(item)
    ids = np.array([rows[row['route'], row['frame']][0] for row in frames])
    for batch_ids in blocks(np.arange(len(frames)), 20):
        offsets = ids[batch_ids]
        ground, context = feature_batch(*data.assets, offsets, 'cpu')
        batch = [frames[index] for index in batch_ids]
        outputs = []
        for index, (model, blob) in enumerate(zip(models, (old, new), strict=True)):
            conditioned = guided_ground(model, ground, batch, args.collection / 'captures/train', rows, rigs, masks=index == 1)
            outputs.append(crosswalk_decode(model.vectors, model(conditioned, context), blob['thresholds'][KIND]))
        for pos, frame_id in enumerate(batch_ids):
            frame = frames[frame_id]
            route, frame_no = frame['route'], frame['frame']
            index, row = rows[route, frame_no]
            folder = args.collection / 'captures/train' / route
            rig = rigs[route]
            overlay = CameraOverlay.from_recording(row, rig, folder)
            for name, predictions in zip(('baseline_elements', 'road_elements'), outputs, strict=True):
                vectors = [{**item, 'inside_review': in_mask(item, data.known[index]),
                            'verified_negative': in_mask(item, data.hard[index]),
                            'direct_negative': in_mask(item, data.direct[index])} for item in predictions[pos]]
                frame[name] = project_frame(vectors, overlay, rig)
            negatives = []
            for item in observed[route, frame_no]:
                points = transform_xy(item['world_polygon_m'], row['label_pose'], inverse=True).round(4).tolist()
                negative = {'kind': KIND, 'geometry': 'Polygon', 'points': points, 'region_id': item['id']}
                projected = project_frame([negative], overlay, rig)[0]
                projected['views'][item['camera']] = [item['pixel_polygon']]
                if item['camera'] == 'front':
                    projected['camera_paths'] = [item['pixel_polygon']]
                negatives.append(projected)
            frame['negative_regions'] = negatives
    result = {'routes': len(manifest['routes']), 'frames': len(frames), 'systematic_frames': 104,
              'matched_source_replay': str(args.reference_replay), 'before_threshold': old['thresholds'][KIND],
              'after_threshold': new['thresholds'][KIND], 'all': summary(frames),
              'systematic': summary([frame for frame in frames if frame['selection'] == 'systematic'])}
    atomic_json(args.output, result)
    initial = max(range(len(frames)), key=lambda index: (
        any(item['direct_negative'] and item['camera_paths'] for item in frames[index]['baseline_elements']),
        bool(frames[index]['reference']), len(frames[index]['negative_regions'])))
    replay = embedded_replay(args.reference_replay)
    replay.update({'frames': frames, 'crosswalk_protocol': result, 'hard_negative_protocol': True,
                   'initial': initial, 'front_examples': {KIND: initial},
                   'map_epoch': next(new[field] for field in ('crosswalk_quality_epoch', 'crosswalk_camera_epoch',
                                      'crosswalk_geometry_epoch', 'crosswalk_negative_epoch', 'epoch') if field in new)})
    if new.get('camera_crosswalk'):
        replay['show_camera_mask'] = True
    payload = json.dumps(replay, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    source = Path(__file__).with_name('town15_perception_viewer.html').read_text()
    args.viewer.write_text(source.replace('<script>\n',
                          f'<script id="embedded-replay" type="application/json">{payload}</script>\n<script>\n', 1))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('collection', 'map', 'features', 'review', 'source', 'candidate', 'reference-replay', 'output', 'viewer'):
        parser.add_argument('--'+name, type=Path, required=True)
    compare(parser.parse_args())
