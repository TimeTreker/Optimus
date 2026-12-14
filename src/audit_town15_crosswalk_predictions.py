"""Compare the published heads on identical Town15 training captures using CPU only."""

import argparse
from base64 import b64encode
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bev_policy import CAMERAS, X_RANGE, Y_RANGE, camera_size
from bev_vector_recordings import temporal_pairs
from cache_town15_perception_routes import Observations
from export_road_context import RoadContext
from export_town15_perception_viewer import projected_records
from export_town15_training_camera_viewer import CameraOverlay
from grounded_traffic import GroundProjection, GroundedTrafficHead
from refine_town15_perception import score
from town15_fit_cache import atomic_json
from traffic_vectors import CELL, ORIGIN, SIZE, TrafficVectorHead
from train_bev_vectors import point_cost
from train_joint_bev import load_model
from train_town15_elements import read_route
from train_town15_reviewed_perception import KINDS, blocks, feature_batch, prepare


KIND = 'crosswalk'


def tagged(vectors, known, visible):
    for item in vectors:
        center = np.asarray(item['points'][:-1]).mean(0)
        row, col = np.floor((center - ORIGIN) / CELL).astype(int)
        in_range = 0 <= row < SIZE[0] and 0 <= col < SIZE[1]
        anchor = tuple(item['cell'])
        yield {**item, 'inside_review': bool(in_range and known[row, col]),
               'anchor_supervised': bool(known[anchor] and visible[anchor]),
               'anchor_camera_visible': bool(visible[anchor])}


def crosswalk_decode(head, output, threshold, *, strict_peaks=False):
    raw = output[KIND].float()
    if strict_peaks:
        logits = raw[:, :1]
        raw = torch.cat((logits.masked_fill(logits != F.max_pool2d(logits, 3, 1, 1), -40.), raw[:, 1:]), dim=1)
    return head.decode({KIND: raw}, {KIND: threshold}, include_cells=True)


def count_stats(vectors, reference, stats):
    stats['detections'] += len(vectors)
    stats['outside_review'] += sum(not item['inside_review'] for item in vectors)
    stats['anchors_outside_supervision'] += sum(not item['anchor_supervised'] for item in vectors)
    stats['frames_with_output'] += bool(vectors)
    stats['frames_without_positive_label'] += not reference
    stats['detections_on_frames_without_positive_label'] += len(vectors) if not reference else 0
    stats['confidence_at_least_0_98'] += sum(item['score'] >= .98 for item in vectors)


def released_counts(path):
    frames = json.loads(path.read_text())['frames']
    result = {'frames': len(frames)}
    for key in ('baseline_elements', 'road_elements'):
        rows = [[item for item in frame[key] if item['kind'] == KIND] for frame in frames]
        result[key] = {'detections': sum(map(len, rows)), 'frames_with_output': sum(map(bool, rows)),
                       'scores_equal_one': sum(item['score'] == 1. for row in rows for item in row),
                       'scores_at_least_0_98': sum(item['score'] >= .98 for row in rows for item in row),
                       'max_per_frame': max(map(len, rows))}
    return result


def cached_audit(args, cache, candidate, original_grounded, labels, known):
    ground, shared = (np.load(args.features / name, mmap_mode='r') for name in ('ground.npy', 'shared.npy'))
    records = {name: Counter() for name in ('new', 'warm_start', 'raw_peak_filter', 'quantized', 'quantized_raw_peak_filter')}
    coverage = Counter()
    for idx in blocks(np.arange(len(ground)), 48):
        projected, context = feature_batch(ground, shared, idx, 'cpu')
        local = known[idx]
        visible = projected[:, 20:].amax(dim=1).numpy() > .5
        coverage['camera_visible_cells'] += int(visible.sum())
        coverage['cells_within_review_and_visible'] += int((local & visible).sum())
        coverage['frames_with_a_crosswalk_label'] += sum(bool(labels[i]) for i in idx)
        coverage['frame_cells'] += int(local.size)
        raw, start = candidate(projected, context), original_grounded(projected, context)
        quantized = {KIND: raw[KIND].bfloat16().float()}
        modes = {'new': (candidate.vectors, raw, False), 'warm_start': (original_grounded.vectors, start, False),
                 'raw_peak_filter': (candidate.vectors, raw, True), 'quantized': (candidate.vectors, quantized, False),
                 'quantized_raw_peak_filter': (candidate.vectors, quantized, True)}
        for name, (head, output, strict_peaks) in modes.items():
            decoded = crosswalk_decode(head, output, .95, strict_peaks=strict_peaks)
            for row, i in enumerate(idx):
                count_stats(list(tagged(decoded[row], local[row], visible[row])), labels[i], records[name])
        if int(idx[-1] + 1) % 960 == 0:
            print(json.dumps({'cached_training_frames_checked': int(idx[-1] + 1), 'total': cache['frames']}), flush=True)
    return {'coverage': dict(coverage), 'at_same_0_95_cutoff': {key: dict(row) for key, row in records.items()}}


def scored_subset(frames, mask, cutoff):
    labels = [row['reference'] for row in frames]
    models = {}
    for field, threshold in zip(('baseline_elements', 'road_elements'), cutoff, strict=True):
        proposals = [[item for item in row[field] if not mask or item['inside_review']] for row in frames]
        metrics = score(proposals, labels, (KIND,), thresholds={KIND: threshold})[0]['classes'][KIND]
        models[field] = metrics
    return models


def sample_ids(rows, labels, reviewed):
    fixed = np.linspace(0, len(rows) - 1, num=4, dtype=int)
    lookup = {row['frame']: i for i, row in enumerate(rows)}
    selected = set(fixed.tolist()) | {lookup[frame] for frame in reviewed}
    positive = [i for i, value in enumerate(labels) if value]
    if positive:
        selected.add(positive[len(positive) // 2])
    return np.array(sorted(selected)), set(fixed)


def project_frame(items, camera, rig):
    projected = []
    for item in items:
        tagged_item = dict(item)
        tagged_item['views'] = {}
        for name in CAMERAS:
            camera.camera = rig[name]
            paths = list(projected_records((item,), camera, (480, 270)))[0][0]['camera_paths']
            tagged_item['views'][name] = paths
        tagged_item['camera_paths'] = tagged_item['views']['front']
        projected.append(tagged_item)
    return projected


def paired_inference(args, manifest, labels, known, read_review, candidate, checkpoint, native, model, context):
    thresholds = (checkpoint['traffic_vectors']['thresholds'][KIND], read_review['candidate_threshold'])
    reviews = {}
    for record in read_review['physical_observations']:
        if record['kind'] == KIND:
            reviews.setdefault(record['route'], []).append(record['frame'])
    view_frames, sample = [], []
    for route in manifest['routes']:
        name, offset, size = route['route'], route['start'], route['frames']
        directory = args.collection / 'captures/train' / name
        rig, rows = read_route(directory, context, checkpoint)
        ids, fixed = sample_ids(rows, labels[offset:offset + size], reviews.get(name, ()))
        pairs, delta = temporal_pairs({'rows': rows, 'time': [row['sim_time_s'] for row in rows]}, ids)
        observations = Observations(directory, rows, rig, camera_size(checkpoint))
        projection = GroundProjection(rig).eval()
        hint = model.camera_parameters(rig)
        inputs = {int(i): observations[int(i)] for i in np.unique(pairs)}
        for sl in blocks(np.arange(len(ids)), 6):
            pair, current = pairs[sl], ids[sl]
            unique, inverse = np.unique(pair, return_inverse=True)
            rgb, lidar, plane = [torch.from_numpy(np.stack([inputs[int(i)][column] for i in unique]))
                                 for column in range(3)]
            params = None if hint is None else hint.expand(len(unique), -1, -1)
            spatial, detail, _ = model.encode_spatial_bev(rgb, lidar, return_detail=True, camera_calibration=params)
            indices = inverse.reshape(pair.shape)
            shared, detail = model.align_bev_history(
                spatial[indices], detail[indices], torch.from_numpy(delta[sl]),
                use_odometry_prior=checkpoint.get('use_odometry_prior', False))
            evidence = projection(rgb[indices[:, -1]], plane[indices[:, -1]])
            old = crosswalk_decode(native, native(detail, shared), thresholds[0])
            new = crosswalk_decode(candidate.vectors, candidate(evidence, shared), thresholds[1])
            for batch, index in enumerate(current):
                index = int(index)
                row = rows[index]
                selection = 'systematic' if index in fixed else 'review_evidence'
                eligible = known[offset + index]
                visible = evidence[batch, 20:].amax(dim=0).numpy() > .5
                reference = labels[offset + index]
                before = list(tagged(old[batch], eligible, visible))
                after = list(tagged(new[batch], eligible, visible))
                distances = point_cost(after, reference)
                if len(reference):
                    for item, distance in zip(after, distances, strict=True):
                        item['nearest_label_error_m'] = float(distance.min())
                frame = {'route': name, 'frame': row['frame'], 'sim_time_s': row['sim_time_s'], 'size': [480, 270],
                         'selection': selection, 'reference': reference, 'baseline_elements': before, 'road_elements': after}
                sample.append(frame)
                camera = CameraOverlay.from_recording(row, rig, directory)
                images = {key: 'data:image/jpeg;base64,' + b64encode((directory / row['files'][key]).read_bytes()).decode('ascii')
                          for key in CAMERAS}
                view = {**frame, 'images': images, 'image': images['front']}
                for key in ('reference', 'baseline_elements', 'road_elements'):
                    view[key] = project_frame(frame[key], camera, rig)
                view_frames.append(view)
        print(json.dumps({'route': name, 'paired_frames': len(ids), 'total': len(sample)}), flush=True)
    return sample, view_frames, thresholds


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    manifest = json.loads((args.features / 'manifest.json').read_text())
    before = torch.load(args.base, map_location='cpu', weights_only=True)
    candidate_record = torch.load(args.candidate, map_location='cpu', weights_only=True)
    original_grounded = GroundedTrafficHead.from_checkpoint(
        torch.load(args.warm_start, map_location='cpu', weights_only=True)).eval()
    candidate = GroundedTrafficHead.from_checkpoint(candidate_record).eval()
    context = RoadContext(args.map.read_text())
    if candidate_record['map_sha256'] != context.map_sha256:
        raise ValueError('The candidate belongs to a different Town15 release')
    labels, known, _, _, _, _ = prepare(args, candidate, manifest)
    labels = [[item for item in vectors if item['kind'] == KIND] for vectors in labels]
    known = np.ascontiguousarray(known[:, KINDS.index(KIND)])
    args.output.mkdir(exist_ok=False)
    audit = cached_audit(args, manifest, candidate, original_grounded, labels, known)
    audit['heldout_published_outputs'] = released_counts(args.heldout_replay)
    atomic_json(args.output / 'coverage-analysis.json', audit)
    print(json.dumps(audit), flush=True)
    review = json.loads((args.collection / 'verified-elements.json').read_text())
    review['candidate_threshold'] = candidate_record['thresholds'][KIND]
    native = TrafficVectorHead.from_checkpoint(before['traffic_vectors']['heads'][0]).eval()
    model = load_model(before).eval().requires_grad_(False)
    sample, frames, cuts = paired_inference(args, manifest, labels, known, review, candidate, before, native, model, context)
    systematic = [row for row in sample if row['selection'] == 'systematic']
    paired = {'frames': len(sample), 'systematic_frames': len(systematic), 'routes': len(manifest['routes']),
              'cutoffs': {'baseline': cuts[0], 'candidate': cuts[1]},
              'all_frames_review_region': scored_subset(sample, True, cuts),
              'systematic_review_region': scored_subset(systematic, True, cuts),
              'systematic_detection_counts': {},
              'labels': sum(len(row['reference']) for row in sample),
              'physical_crosswalks_verified_collection': sum(item['kind'] == KIND for item in review['physical_observations'])}
    for key in ('baseline_elements', 'road_elements'):
        totals = Counter()
        for row in systematic:
            count_stats(row[key], row['reference'], totals)
        paired['systematic_detection_counts'][key] = dict(totals)
    atomic_json(args.output / 'report.json', {**audit, 'paired_training_frames': paired})
    atomic_json(args.output / 'paired-vectors.json', sample)
    initial = max(range(len(frames)), key=lambda i: (
        bool(frames[i]['reference']), bool(frames[i]['baseline_elements']),
        sum(bool(p['camera_paths']) and not p['inside_review'] for p in frames[i]['road_elements'])))
    replay = {'model': 'TemporalBEV', 'map_epoch': candidate_record['epoch'], 'initial': initial,
              'split_label': 'Town15 训练集', 'crosswalk_protocol': paired,
              'bev_bounds': [X_RANGE[0] - 1, X_RANGE[1] + 1, Y_RANGE[0] - 1, Y_RANGE[1] + 1],
              'classes': {KIND: '人行横道'}, 'front_examples': {KIND: initial}, 'frames': frames}
    # Keep four original camera images in a single file so playback works with file:// URLs.
    for frame in frames:
        frame.pop('image')
    payload = json.dumps(replay, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    template = Path(__file__).with_name('town15_perception_viewer.html').read_text()
    args.viewer.write_text(template.replace('<script>\n', f'<script id="embedded-replay" type="application/json">{payload}</script>\n<script>\n', 1))
    print(json.dumps(paired), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('collection', 'map', 'features', 'base', 'candidate', 'warm-start', 'heldout-replay', 'output', 'viewer'):
        parser.add_argument('--' + argument, type=Path, required=True)
    main(parser.parse_args())
