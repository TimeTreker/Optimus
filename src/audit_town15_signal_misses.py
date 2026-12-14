"""Export pixel and connected-region signal misses from the unchanged Town15 validation set."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from image_semantics import ImageSegmentationHead
from pack_town15_rare_pixels import SIZE, sensor_roi
from project_road_camera import mount_matrix, transform
from rare_image_semantics import RARE_CLASS_IDS, blend_rare_logits, refine_pixels
from review_town15_continuation import load_refiner
from town15_fit_cache import atomic_json
from train_town15_rare_pixels import Validation, image_tensor


LOW_CUT = .50
LABEL_COLOR = (40, 213, 255)
PREDICTION_COLOR = (83, 75, 245)


def rect(bounds, margin):
    x, y, width, height = (int(value) for value in bounds)
    return (max(x - margin, 0), max(y - margin, 0), min(x + width + margin, SIZE[0]),
            min(y + height + margin, SIZE[1]))


def save_jpeg(path, bgr):
    if not cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(f'Could not write {path}')


def paint(image, mask, color):
    picture = image.copy()
    picture[mask] = np.rint(.42 * image[mask] + .58 * np.asarray(color)).astype(np.uint8)
    return picture


def panels(folder, name, image, mask, predicted, low, bounds, candidate):
    folder.mkdir(exist_ok=True)
    x, y, w, h = (int(value) for value in bounds)
    x1, y1, x2, y2 = rect(bounds, max(15, int(max(w, h) * .62)))
    crop = np.s_[y1:y2, x1:x2]
    full = image.copy()
    cv2.rectangle(full, (x1, y1), (x2 - 1, y2 - 1), LABEL_COLOR, 1)
    label = paint(image, mask, LABEL_COLOR)
    cv2.rectangle(label, (x, y), (x + w - 1, y + h - 1), LABEL_COLOR, 1)
    items = {'full': full, 'rgb': image[crop], 'label': label[crop],
             'published': paint(image, predicted, PREDICTION_COLOR)[crop],
             'low': paint(image, low, PREDICTION_COLOR)[crop]}
    if candidate is not None:
        items['candidate'] = paint(image, candidate, PREDICTION_COLOR)[crop]
    for field, picture in items.items():
        save_jpeg(folder / f'{name}-{field}.jpg', picture)
    return {field: f'{folder.name}/{name}-{field}.jpg' for field in items}


def unlabelled_housings(plan, evidence, row, known):
    pose = evidence['pose']
    xyz = np.asarray(pose['xyz_m'])
    calibration = plan['routes'][row['route']]['calibration'][row['camera']]
    ego = transform(xyz, yaw_deg=math.degrees(pose['yaw_rad']), pitch_deg=pose['pitch_deg'], roll_deg=pose['roll_deg'])
    camera = np.linalg.inv(ego @ mount_matrix(calibration))
    focal = SIZE[0] / (2 * math.tan(math.radians(float(calibration['attributes']['fov'])) / 2))
    for index, head in enumerate(plan['light_housings']):
        center, extent = np.asarray(head['xyz']), np.asarray(head['extent'])
        if np.linalg.norm(center[:2] - xyz[:2]) > 57:
            continue
        hit = sensor_roi(center, extent, camera, focal)
        if hit is None:
            continue
        start, end = hit
        width, height = end - start
        if width < 3 or height < 8 or height > 74 or (start < 1).any() or (end >= np.asarray(SIZE) - 1).any():
            continue
        xy = np.floor(start).astype(int)
        wh = np.ceil(end).astype(int) - xy
        x1, y1, x2, y2 = rect((*xy, *wh), 3)
        if not known[y1:y2, x1:x2].any():
            yield index, (*xy, *wh)


def component_rows(index, info, image, label, score, published, candidate, folder):
    foreground = label == 2
    _, components, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8), connectivity=8)
    for number, bounds in enumerate(stats[1:], 1):
        area = int(bounds[4])
        region = components == number
        overlap = int(np.count_nonzero(region & published))
        fraction = overlap / area
        recovery = int(np.count_nonzero(region & (score >= LOW_CUT)))
        x1, y1, x2, y2 = rect(bounds[:4], max(3, int(min(bounds[2:4]) * .45)))
        nearby = int(np.count_nonzero(published[y1:y2, x1:x2])) - overlap
        reason = 'mostly_covered'
        if fraction < .95:
            if overlap == 0:
                reason = 'nearby_mask' if nearby >= 2 else 'no_overlap'
            elif fraction < .5:
                reason = 'partial_low'
            else:
                reason = 'partial_high'
        key = f'{index:04d}-{number:02d}'
        yield {'id': key, **info, 'category': reason, 'area': area, 'matched': overlap, 'low_matched': recovery,
               'candidate_matched': None if candidate is None else int(np.count_nonzero(region & candidate)),
               'score_max': float(score[region].max()), 'score_median': float(np.median(score[region])),
               'images': panels(folder, key, image, region, published, score >= LOW_CUT, bounds[:4], candidate)}


@torch.inference_mode()
def audit(args):
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    manifest = json.loads((args.pack / 'manifest.json').read_text())
    plan = json.loads(args.plan.read_text())
    bundle = torch.load(args.model, map_location='cpu', weights_only=True)
    prior = bundle['rare_refinement']
    if len({manifest['map_sha256'], plan['map_sha256'], prior['map_sha256']}) != 1 or prior['signal_support_mode'] != 'raw':
        raise ValueError('The validation data and model must belong to the same Town15 release')
    initial = ImageSegmentationHead.from_checkpoint(bundle).eval()
    initial.encoder.cpu_bf16 = True
    signal, lane = (load_refiner(prior[key]) for key in ('signal_weights', 'weights'))
    alternative, candidate_thresholds = None, None
    if args.candidate is not None:
        future = torch.load(args.candidate, map_location='cpu', weights_only=True)['rare_refinement']
        if future['map_sha256'] != prior['map_sha256']:
            raise ValueError('The candidate model must belong to Town15')
        alternative = load_refiner(future['signal_weights'])
        candidate_thresholds = (future['thresholds'][0], prior['thresholds'][1])
    annotated = [(index, row) for index, row in enumerate(manifest['validation']) if row['positive'][0] > 0]
    traces = {(row['route'], row['frame']): row for row in plan['validation']}
    selected = Validation([row for _, row in annotated], args.pack)
    folder = args.output / args.assets
    folder.mkdir(exist_ok=False)
    cases, gaps = [], []
    manual = {} if args.manual is None else json.loads(args.manual.read_text())
    offset = 0
    for image, packed in DataLoader(selected, batch_size=16, num_workers=3):
        rgb = image_tensor(image, 'cpu')
        with torch.autocast('cpu', dtype=torch.bfloat16):
            context, _ = initial.decoder(rgb, *initial.encode(rgb))
            logits = refine_pixels(lane, rgb, signal)
            candidate_mask = None
            if alternative is not None:
                alt_logits = torch.stack((alternative(rgb)[:, 0], logits[:, 1]), dim=1)
                candidate_mask = (blend_rare_logits(context, alt_logits, candidate_thresholds).argmax(1)
                                  == RARE_CLASS_IDS[0]).numpy()
        predicted = (blend_rare_logits(context, logits, prior['thresholds']).argmax(1) == RARE_CLASS_IDS[0]).numpy()
        probability = logits[:, 0].float().sigmoid().numpy()
        for local, (tensor, packed_label, score, mask) in enumerate(zip(image, packed, probability, predicted, strict=True)):
            index, row = annotated[offset + local]
            info = {key: row[key] for key in ('route', 'frame', 'camera')}
            picture = cv2.cvtColor(tensor.numpy().transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
            label = packed_label.numpy() & 3
            replacement = None if candidate_mask is None else candidate_mask[local]
            cases.extend(component_rows(index, info, picture, label, score, mask, replacement, folder))
            evidence = traces[row['route'], row['frame']]
            for number, bounds in unlabelled_housings(plan, evidence, row, label == 2):
                gap_id = f'{index:04d}-g{number:02d}'
                gaps.append({'id': gap_id, **info, 'category': 'annotation_candidate',
                             'images': panels(folder, gap_id, picture, label == 2, mask, score >= LOW_CUT,
                                              bounds, replacement)})
            for number, bounds in enumerate(manual.get(str(index), [])):
                gap_id = f'{index:04d}-m{number:02d}'
                gaps.append({'id': gap_id, **info, 'category': 'confirmed_label_gap',
                             'images': panels(folder, gap_id, picture, label == 2, mask, score >= LOW_CUT,
                                              bounds, replacement)})
        offset += len(image)
    total, matched = sum(r['area'] for r in cases), sum(r['matched'] for r in cases)
    atomic_json(args.output / args.report, {
        'validation_views': len(manifest['validation']), 'positive_views': len(annotated),
        'threshold': prior['thresholds'][0], 'low_threshold': LOW_CUT, 'label_pixels': total,
        'matched_pixels': matched, 'cases': cases + gaps, 'continued_threshold': candidate_thresholds,
    })
    print(json.dumps({'labelled_regions': len(cases), 'projected_gaps': len(gaps), 'label_pixels': total,
                      'matched_pixels': matched}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pack', 'plan', 'model', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--manual', type=Path)
    parser.add_argument('--assets', default='baseline-images')
    parser.add_argument('--report', default='baseline.json')
    parser.add_argument('--threads', type=int, default=18)
    audit(parser.parse_args())
