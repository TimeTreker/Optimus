"""Train image paint masks, then test their value for the existing BEV crosswalk head."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from bev_policy import CAMERAS, camera_size
from cache_town15_perception_routes import Observations
from grounded_traffic import GroundedTrafficHead, GroundProjection
from town15_fit_cache import atomic_json
from traffic_vectors import SIZE
from train_town15_crosswalk_geometry import geometry_loss, geometry_metrics, load_data, weights
from train_town15_crosswalk_negatives import KIND, evaluate, weighted_negative
from train_town15_reviewed_perception import blocks, feature_batch


class ImageLabels(Dataset):
    def __init__(self, root, captures, records, split):
        self.root, self.captures = root, captures
        self.records = [row for row in records if row['split'] == split]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.captures / record['image']) as image:
            rgb = np.asarray(image.convert('RGB')).transpose(2, 0, 1).copy()
        with Image.open(self.root / record['mask']) as image:
            mask = np.asarray(image).copy()
        return rgb, mask, record['hard_negative']


def image_loss(logits, labels):
    known, target = labels > 0, labels == 2
    pos = (F.softplus(-logits) * target).sum() / target.sum().clamp_min(1)
    bg = known & ~target
    neg = (F.softplus(logits) * bg).sum() / bg.sum().clamp_min(1)
    probability = logits.sigmoid() * known
    dice = (2 * (probability * target).sum() + 1.) / (probability.sum() + target.sum() + 1.)
    return pos + neg + .35 * (1 - dice)


@torch.inference_mode()
def score_image(head, loader, args):
    head.eval()
    totals = Counter()
    for rgb, labels, hard in loader:
        rgb, labels, hard = (tensor.to(args.device, non_blocking=True) for tensor in (rgb, labels, hard))
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            prediction = head(rgb)[:, 0].float().sigmoid() >= .5
        fg, bg = labels == 2, labels == 1
        checked_hard = bg & hard[:, None, None]
        totals.update(tp=int((prediction & fg).sum()), fp=int((prediction & bg).sum()), fn=int((~prediction & fg).sum()),
                      hard_fp=int((prediction & checked_hard).sum()), hard_total=int(checked_hard.sum()))
    tp, fp, fn = (totals[key] for key in ('tp', 'fp', 'fn'))
    return {**totals, 'iou': tp / max(1, tp + fp + fn), 'recall': tp / max(1, tp + fn),
            'precision': tp / max(1, tp + fp), 'hard_background_false_positive_rate':
                totals['hard_fp'] / max(1, totals['hard_total'])}


def fit_image(args, head, label_manifest):
    train, monitor = (DataLoader(ImageLabels(args.image_labels, args.collection / 'captures/train',
                                            label_manifest['records'], split),
                                 batch_size=args.image_batch_size, shuffle=split == 'fit', num_workers=4,
                                 pin_memory=args.device == 'cuda', persistent_workers=True)
                       for split in ('fit', 'validation'))
    if not len(train) or not len(monitor):
        raise ValueError('Need training and validation camera masks')
    view = head.camera_crosswalk.view.requires_grad_(True)
    optimizer = torch.optim.AdamW(view.parameters(), lr=.0015, weight_decay=.0003)
    best, history = None, []
    for epoch in range(1, args.image_epochs + 1):
        view.train()
        total, count = 0., 0
        for rgb, label, _ in train:
            rgb, label = (tensor.to(args.device, non_blocking=True) for tensor in (rgb, label))
            if bool(torch.rand(()) < .5):
                rgb, label = rgb.flip(-1), label.flip(-1)
            gain = .82 + .36 * torch.rand((len(rgb), 1, 1, 1), device=args.device)
            rgb = (rgb.float() * gain).clamp(0, 255)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
                logit = view(rgb)[:, 0].float()
            loss = image_loss(logit, label)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite image segmentation loss')
            loss.backward()
            nn.utils.clip_grad_norm_(view.parameters(), 5.)
            optimizer.step()
            count += len(rgb)
            total += float(loss.detach()) * len(rgb)
        result = score_image(view, monitor, args)
        row = {'epoch': epoch, 'loss': total / count, **result}
        history.append(row)
        rank = row['iou'] - .25 * row['hard_background_false_positive_rate']
        if best is None or rank > best[0]:
            best = rank, row, weights(view)
        atomic_json(args.output / 'image-validation.json', {'history': history, 'selected': best[1]})
        print(json.dumps({'camera': row}), flush=True)
    view.load_state_dict(best[2])
    view.eval().requires_grad_(False)
    return best[1]


class SelectedObservations(Dataset):
    def __init__(self, folder, rows, rig, size, ids):
        self.observations = Observations(folder, rows, rig, size)
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, position):
        row = int(self.ids[position])
        rgb, _, plane, _ = self.observations[row]
        return row, rgb, plane


@torch.inference_mode()
def add_camera_features(args, head, data, backbone, manifest):
    ground, shared = data.assets
    used = np.union1d(data.fit, data.validation)
    guided = np.zeros((manifest['frames'], 32, *SIZE), dtype=np.float16)
    guided[:, :24] = ground
    for route in manifest['routes']:
        offset, frames = route['start'], route['frames']
        indices = used[(used >= offset) & (used < offset + frames)] - offset
        if not len(indices):
            continue
        directory = args.collection / 'captures/train' / route['route']
        meta = json.loads((directory / 'manifest.json').read_text())
        rig = meta['calibration']
        rows = list(map(json.loads, (directory / 'samples.jsonl').read_text().splitlines()))
        projection = GroundProjection(rig).to(args.device)
        loader = DataLoader(SelectedObservations(directory, rows, rig, camera_size(backbone), indices),
                            batch_size=12, num_workers=3, pin_memory=args.device == 'cuda')
        for idx, rgb, surfaces in loader:
            rgb, surfaces = (value.to(args.device, non_blocking=True) for value in (rgb, surfaces))
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
                evidence, _ = head.camera_features(rgb, surfaces, projection)
            guided[offset + idx.numpy(), 24:] = evidence.cpu().half().numpy()
    data.assets = guided, shared
    return len(used)


def fit_bev_epoch(head, optimizer, data, rng, args):
    hits = data.fit[(data.cells[data.fit] >= 0).any(1)]
    extra = rng.choice(hits, len(hits) // 2, replace=True)
    order = rng.permutation(np.r_[data.fit, extra])
    total = 0.
    for ids in blocks(order, args.batch_size):
        evidence, shared = feature_batch(*data.assets, ids, args.device)
        anchors, offsets, known, hard = (torch.from_numpy(array[ids]).to(args.device)
                                         for array in (data.cells, data.offsets, data.known, data.hard))
        visible = evidence[:, 20:24].amax(1) > .5
        if rng.random() < .5:
            ground = F.pixel_unshuffle(F.pixel_shuffle(evidence[:, :24], 2).flip(-1), 2)
            cues = F.pixel_unshuffle(F.pixel_shuffle(evidence[:, 24:], 2).flip(-1), 2)
            evidence = torch.cat((ground, cues), 1)
            shared, visible, known, hard = (value.flip(-1) for value in (shared, visible, known, hard))
            y = anchors.remainder(SIZE[1])
            anchors = torch.where(anchors >= 0, anchors - 2 * y + SIZE[1] - 1, anchors)
            offsets = offsets * offsets.new_tensor((1., -1.))
        positive = torch.zeros((len(ids), SIZE[0] * SIZE[1]), device=args.device)
        positive.scatter_add_(1, anchors.long().clamp_min(0), (anchors >= 0).float())
        positive = positive.unflatten(1, SIZE)
        safe = F.max_pool2d(positive[:, None], 3, 1, 1)[:, 0] == 0
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            prediction = head(evidence, shared)[KIND].float()
        logits = prediction[:, 0]
        pos = (F.softplus(-logits) * positive).sum() / positive.sum().clamp_min(1)
        bg = weighted_negative(logits, safe & hard)
        local = weighted_negative(logits, safe & known & ~hard & visible)
        geometry = geometry_loss(prediction, anchors, offsets) if bool((anchors >= 0).any()) else logits.new_zeros(())
        loss = pos + 1.7 * bg + .35 * local + .8 * geometry
        if not torch.isfinite(loss):
            raise ValueError('Non-finite camera-guided BEV loss')
        loss.backward()
        nn.utils.clip_grad_norm_(head.camera_crosswalk.parameters(), 5.)
        optimizer.step()
        total += float(loss.detach()) * len(ids)
    return total / len(order)


def rank(row):
    return (row['matched'] - 1.25 * row['direct_negative_detections'] - .25 * row['verified_negative_detections'],
            row['f1'], -row['all_detections'])


def train(args):
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.manual_seed(15370)
    source = torch.load(args.source, map_location='cpu', weights_only=True)
    backbone = torch.load(args.backbone, map_location='cpu', weights_only=True)
    manifest = json.loads((args.features / 'manifest.json').read_text())
    label_manifest = json.loads((args.image_labels / 'manifest.json').read_text())
    if {source['map_sha256'], label_manifest['map_sha256']} != {manifest['map_sha256']}:
        raise ValueError('Camera region labels and training cache disagree')
    baseline = GroundedTrafficHead.from_checkpoint(source).eval().requires_grad_(False).to(args.device)
    head = GroundedTrafficHead(source['kinds'], refinement_kinds=source['refinement_kinds'],
                              geometry_refinement_kinds=source['geometry_refinement_kinds'], camera_crosswalk=True).eval()
    incompat = head.load_state_dict(source['state_dict'], strict=False)
    if incompat.unexpected_keys or any(not key.startswith('camera_crosswalk.') for key in incompat.missing_keys):
        raise ValueError(f'Unexpected difference from the BEV baseline: {incompat}')
    args.output.mkdir(exist_ok=False)
    head.requires_grad_(False).to(args.device)
    if args.segmentation_weights:
        saved = torch.load(args.segmentation_weights, map_location='cpu', weights_only=True)
        head.camera_crosswalk.view.load_state_dict(saved['state_dict'])
        image = saved['validation']
    else:
        image = fit_image(args, head, label_manifest)
    torch.save({'state_dict': weights(head.camera_crosswalk.view), 'validation': image}, args.output / 'camera-mask.pt')
    data = load_data(SimpleNamespace(collection=args.collection, map=args.map, positives=args.positives,
                                     negative_review=args.negatives, features=args.features), source, baseline)
    fixed_cut = source['thresholds'][KIND]
    report = {'image_validation': image, 'baseline': evaluate(baseline, data, args)[fixed_cut],
              'baseline_geometry': geometry_metrics(baseline, data, data.validation, args), 'history': []}
    report['projected_camera_frames'] = add_camera_features(args, head, data, backbone, manifest)
    # The image segmentation weights are selected on camera pixels before BEV training begins.
    head.camera_crosswalk.fit.requires_grad_(True)
    head.camera_crosswalk.context.requires_grad_(True)
    optimizer = torch.optim.AdamW((parameter for parameter in head.parameters() if parameter.requires_grad),
                                  lr=.0012, weight_decay=.0002)
    rng = np.random.default_rng(15370)
    best = None
    for epoch in range(1, args.bev_epochs + 1):
        loss = fit_bev_epoch(head, optimizer, data, rng, args)
        row = {'epoch': epoch, 'loss': loss, **evaluate(head, data, args)[fixed_cut]}
        report['history'].append(row)
        if best is None or rank(row) > rank(best[0]):
            best = row, weights(head)
        atomic_json(args.output / 'progress.json', report)
        print(json.dumps({'bev': row}), flush=True)
    if any(not torch.equal(value, best[1][key]) for key, value in source['state_dict'].items()):
        raise ValueError('The controlled BEV baseline changed during camera adaptation')
    head.load_state_dict(best[1])
    report['selected'] = best[0]
    report['selected_geometry'] = geometry_metrics(head, data, data.validation, args)
    torch.save({**source, 'state_dict': best[1], 'camera_crosswalk': True,
                'crosswalk_camera_epoch': best[0]['epoch'], 'image_supervision_epoch': image['epoch']},
               args.output / 'crosswalk-camera-head.pt')
    atomic_json(args.output / 'validation.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('collection', 'map', 'source', 'backbone', 'features', 'image-labels', 'positives', 'negatives', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--segmentation-weights', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--image-epochs', type=int, default=14)
    parser.add_argument('--image-batch-size', type=int, default=20)
    parser.add_argument('--bev-epochs', type=int, default=18)
    parser.add_argument('--batch-size', type=int, default=32)
    train(parser.parse_args())
