"""Harvest additional visible signal heads from the existing, disjoint Town15 training archive."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from audit_town15_element_collection import read_frozen_test
from bev_policy import CAMERAS
from export_road_context import RoadContext
from pack_town15_rare_pixels import PATCH, SIZE
from plan_town15_rare_pixels import candidate_frames, diverse
from town15_fit_cache import atomic_json
from train_town15_signal_specialist import MineFrames


worker_data = None


def initialize(rows, plan, bases, archive):
    global worker_data
    cv2.setNumThreads(1)
    worker_data = MineFrames(rows, plan, bases, archive)


def view_patches(index):
    rgb, label = worker_data[index]
    row, camera = worker_data.rows[index]
    _, _, stats, centers = cv2.connectedComponentsWithStats((label == 2).astype(np.uint8), connectivity=8)
    width, height = PATCH
    samples, chosen = [], []
    for stat, center in zip(stats[1:], centers[1:], strict=True):
        if stat[4] < 6 or any(np.linalg.norm(center - other) < 35 for other in chosen):
            continue
        x, y = center.round().astype(int)
        x0, y0 = np.clip((x - width // 2, y - height // 2), 0, (SIZE[0] - width, SIZE[1] - height))
        crop = np.s_[y0:y0 + height, x0:x0 + width]
        patch = np.dstack((rgb.transpose(1, 2, 0)[crop], label[crop]))
        samples.append((int(stat[4]), patch.tobytes()))
        chosen.append(center)
    return (row['route'], row['frame'], camera), samples


def main(args):
    plan = json.loads(args.plan.read_text())
    lock = json.loads(args.lock.read_text())
    context = RoadContext(args.map.read_text())
    if len({plan['map_sha256'], lock['map_sha256'], context.map_sha256}) != 1:
        raise ValueError('Town15 geometry and split disagree')
    frozen = read_frozen_test(args.heldout, lock)
    head_centers = np.asarray([head['xyz'] for head in plan['light_housings']])
    reserved = np.asarray([head['id'] in plan['reserved_light_ids'] for head in plan['light_housings']])
    records, xyz, specifications, distances = candidate_frames(args, frozen, context.map_sha256, head_centers, 68.)
    fit_keys = {(row['route'], row['frame']) for row in plan['fit']}
    validation_routes = {row['route'] for row in plan['validation']}
    eligible = (distances[:, reserved].min(1) >= 90) & (distances[:, ~reserved].min(1) < 56)
    queue = [int(i) for i in np.flatnonzero(eligible)
             if (records[i]['route'], records[i]['frame']) not in fit_keys and records[i]['route'] not in validation_routes]
    sample = diverse(queue, xyz, np.random.default_rng(81266), args.frames)
    rows = sorted((records[i] for i in sample), key=lambda row: (row['route'], row['frame']))
    if not rows:
        raise ValueError('No eligible additional Town15 traffic-light recording')
    active_plan = {**plan, 'routes': specifications}
    bases = np.asarray([item['world'] for item in context.signals if item['kind'] == 'traffic_light'])
    print(json.dumps({'eligible_frames': len(queue), 'sampled_frames': len(rows)}), flush=True)
    args.output.mkdir()
    counts, sources = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(rows, active_plan, bases, args.archive)) as executor:
        with (args.output / 'positives.bin').open('wb') as output:
            for index, (source, samples) in enumerate(executor.map(view_patches, range(len(rows) * len(CAMERAS)),
                                                                  chunksize=15), 1):
                for area, pixels in samples:
                    counts.append(area)
                    sources.append(source)
                    output.write(pixels)
                if index % 4000 == 0:
                    print(json.dumps({'camera_views': index, 'positive_patches': len(counts)}), flush=True)
    np.save(args.output / 'areas.npy', np.asarray(counts, dtype=np.int32), allow_pickle=False)
    audit = {'map_sha256': context.map_sha256, 'frozen_sites_verified': sorted(lock['sites']),
             'minimum_to_reserved_m': float(distances[sample][:, reserved].min()),
             'eligible_frames': len(queue), 'sampled_frames': len(rows), 'positive_patches': len(counts),
             'positive_views': len(set(sources)), 'positive_recordings': len({item[0] for item in sources}),
             'sources': sorted(set(sources)), 'patch_shape': [PATCH[1], PATCH[0], 4]}
    if not counts:
        raise ValueError('The additional archive has no confirmed signal crops')
    atomic_json(args.output / 'report.json', audit)
    print(json.dumps({key: value for key, value in audit.items() if key != 'sources'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'plan', 'lock', 'map', 'heldout', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--frames', type=int, default=5200)
    parser.add_argument('--workers', type=int, default=9)
    main(parser.parse_args())
