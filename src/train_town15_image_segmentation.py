"""Train and validate a full-image semantic head with a frozen DINOv3 camera encoder."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from bev_policy import CAMERAS
from dinov3_camera import encoder_config
from image_semantics import CLASS_NAMES, ImageSegmentationHead
from town15_fit_cache import atomic_json


def records(recordings, labels, split):
    index = json.loads((recordings / 'manifest.json').read_text())
    target = json.loads((labels / 'manifest.json').read_text())
    if not index['frozen_site_hashes_verified'] or index['map_sha256'] != target['map_sha256']:
        raise ValueError('Recording and label provenance differs')
    routes = [route for route in index['routes'] if route['split'] == split]
    info = {report['route']: report for report in target['reports']}
    result = []
    counts = Counter()
    positive = 0
    for route in routes:
        name = route['route']
        summary = info[name]
        if split != summary['split'] or name.startswith('test-') != (split == 'test'):
            raise ValueError(f'Inconsistent data split for {name}')
        rows = json.loads((recordings / name / 'frames.json').read_text())
        if len(rows) != route['frames'] or summary['images'] != len(CAMERAS)*len(rows):
            raise ValueError(f'Incomplete frame labels for {name}')
        for row in rows:
            if row['split'] != split:
                raise ValueError('A recorded frame belongs to a different split')
            for camera in CAMERAS:
                files = row['files'][camera]
                mask = labels / name / files['mask']
                result.append((recordings / name / files['rgb'], mask, mask.with_suffix('.crosswalk.png'),
                               name, row['source_frame'], camera))
        counts.update({int(key): value for key, value in summary['scene_pixel_counts'].items()})
        positive += summary['crosswalk_positive_images']
    if not result:
        raise ValueError(f'No labeled {split} frames')
    details = {'routes': [route['route'] for route in routes], 'frames': len(result)//len(CAMERAS),
               'images': len(result), 'crosswalk_positive_images': positive, 'scene_pixel_counts': dict(counts)}
    return result, details, index


def read_image(path, mode):
    with Image.open(path) as image:
        return np.asarray(image.convert(mode)).copy()


class Images(Dataset):
    def __init__(self, rows, *, targets=True, features=None):
        self.rows, self.targets, self.features = rows, targets, features

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        rgb, scene, paint, *_ = self.rows[index]
        image = read_image(rgb, 'RGB').transpose(2, 0, 1)
        if not self.targets:
            return image
        observation = (image, read_image(scene, 'L'), read_image(paint, 'L'))
        if self.features is None:
            return observation
        return (*observation, self.features[0][index], self.features[1][index])


def loader(dataset, args, *, shuffle=False):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
                      pin_memory=args.device == 'cuda', persistent_workers=args.workers > 0)


@torch.inference_mode()
def cache_features(model, rows, args, split):
    arrays = None
    written = 0
    for images in loader(Images(rows, targets=False), args):
        values = model.encode(images.to(args.device, non_blocking=True).float() / 255.)
        if arrays is None:
            arrays = [np.empty((len(rows), *value.shape[1:]), dtype=np.float16) for value in values]
        for array, value in zip(arrays, values, strict=True):
            array[written:written+len(value)] = value.cpu().half().numpy()
        written += len(images)
        if written >= len(rows) or (written // 1000 != (written - len(images)) // 1000):
            print(json.dumps({'phase': 'encoding', 'split': split, 'images': written, 'total': len(rows)}), flush=True)
    return arrays


def class_weights(counts, device):
    distribution = torch.tensor([counts.get(index, 0) for index in range(len(CLASS_NAMES))], dtype=torch.float32)
    typical = distribution[distribution > 0].median()
    return (distribution.clamp_min(1.) / typical).pow(-.25).clamp(.45, 3.).to(device)


def objective(scene, crosswalk, labels, paint, weights, crosswalk_weight):
    loss_scene = F.cross_entropy(scene.float(), labels.long(), weight=weights, ignore_index=255)
    logit = crosswalk.float()
    fg, bg = paint == 2, paint == 1
    probability = logit.sigmoid()
    pos = (F.softplus(-logit) * fg).sum() / fg.sum().clamp_min(1)
    neg = (F.softplus(logit) * probability.square() * bg).sum() / bg.sum().clamp_min(1)
    overlap = (2. * (probability * fg).sum() + 1.) / ((probability * (fg | bg)).sum() + fg.sum() + 1.)
    loss_paint = pos + 3. * neg + .25 * (1. - overlap)
    return loss_scene + crosswalk_weight * loss_paint, loss_scene, loss_paint


def run_epoch(model, batches, args, weights, *, optimizer=None, crosswalk_weight=.40):
    fitting = optimizer is not None
    model.train(fitting)
    total = np.zeros(3)
    count = 0
    classes = len(CLASS_NAMES)
    confusion = torch.zeros(classes**2, dtype=torch.long, device=args.device)
    paint_counts = torch.zeros(4, dtype=torch.long, device=args.device)
    for batch in batches:
        rgb, labels, paint, *features = (x.to(args.device, non_blocking=True) for x in batch)
        rgb = rgb.float() / 255.
        if args.device == 'cpu':
            rgb = rgb.contiguous(memory_format=torch.channels_last)
            features = [value.contiguous(memory_format=torch.channels_last) for value in features]
        if fitting:
            optimizer.zero_grad(set_to_none=True)
            if bool(torch.rand(()) < .5):
                rgb, labels, paint, *features = (value.flip(-1) for value in (rgb, labels, paint, *features))
            brightness = .85 + .30 * torch.rand((len(rgb), 1, 1, 1), device=args.device)
            rgb = (rgb * brightness).clamp_(0., 1.)
        with torch.set_grad_enabled(fitting):
            with torch.autocast(args.device, dtype=torch.bfloat16):
                scene, crosswalk = model.decoder(rgb, *features)
            losses = objective(scene, crosswalk, labels, paint, weights, crosswalk_weight)
        if not torch.isfinite(losses[0]):
            raise ValueError('Non-finite semantic segmentation loss')
        if fitting:
            losses[0].backward()
            torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 5.)
            optimizer.step()
        else:
            predicted = scene.argmax(1)
            keep = labels != 255
            pairs = labels[keep].long() * classes + predicted[keep]
            confusion += torch.bincount(pairs, minlength=classes**2)
            positive = crosswalk >= 0.
            fg, bg = paint == 2, paint == 1
            paint_counts += torch.stack(((positive & fg).sum(), (positive & bg).sum(),
                                         (~positive & fg).sum(), bg.sum()))
        count += len(rgb)
        total += np.array([float(value.detach()) for value in losses]) * len(rgb)
    report = dict(zip(('loss', 'scene_loss', 'crosswalk_loss'), (total/count).tolist(), strict=True))
    if not fitting:
        report.update(metrics(confusion.cpu().numpy().reshape(classes, classes), paint_counts.cpu().numpy()))
    return report


def metrics(confusion, paint_counts):
    true = confusion.sum(1)
    predicted = confusion.sum(0)
    hit = confusion.diagonal()
    union = true + predicted - hit
    iou = hit / np.maximum(union, 1)
    tp, fp, fn, bg = (int(value) for value in paint_counts)
    return {'miou': float(iou[true > 0].mean()), 'pixel_accuracy': float(hit.sum() / max(true.sum(), 1)),
            'per_class': {name: {'target_pixels': int(true[i]), 'predicted_pixels': int(predicted[i]),
                                 'iou': float(iou[i]) if true[i] else None} for i,name in enumerate(CLASS_NAMES)},
            'crosswalk': {'iou': tp / (tp+fp+fn) if tp+fn else None, 'recall': tp / (tp+fn) if tp+fn else None,
                          'precision': tp / (tp+fp) if tp+fp else None, 'reference_pixels': tp+fn,
                          'background_fpr': fp / bg if bg else None}}


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(1502)
    fit, fit_info, data = records(args.recordings, args.labels, 'fit')
    validation, val_info, _ = records(args.recordings, args.labels, 'validation')
    if set(fit_info['routes']) & set(val_info['routes']) or any(item['split'] == 'test' for item in data['routes']):
        raise ValueError('Only development data may enter training')
    encoder = encoder_config(args.pretrained, 0)
    model = ImageSegmentationHead(encoder)
    model.encoder.load_pretrained(args.pretrained)
    warm_epoch = None
    if args.warm_start:
        warm = torch.load(args.warm_start,map_location='cpu',weights_only=True)
        if (warm['encoder'] != encoder or warm['map_sha256'] != data['map_sha256']
                or not set(warm['fit_routes']) <= set(fit_info['routes'])
                or not set(warm['validation_routes']) <= set(val_info['routes'])):
            raise ValueError('Warm-start model used a different encoder, map, or split')
        model.load_state_dict(warm['model'])
        warm_epoch = warm['epoch']
    model.to(args.device)
    if args.device == 'cpu':
        model.encoder.cpu_bf16 = True
        model.decoder.to(memory_format=torch.channels_last)
    args.output.mkdir(exist_ok=False)
    report = {'data': {'fit': fit_info, 'validation': val_info}, 'class_names': CLASS_NAMES,
              'map_sha256': data['map_sha256'], 'encoder': encoder, 'history': [],
              'initial_segmentation_epoch': warm_epoch}
    atomic_json(args.output / 'progress.json', report)
    cached = [cache_features(model, rows, args, split)
              for rows, split in ((fit, 'fit'), (validation, 'validation'))]
    loaders = [loader(Images(rows, features=features), args, shuffle=shuffle)
               for rows,features,shuffle in ((fit,cached[0],True),(validation,cached[1],False))]
    weights = class_weights(fit_info['scene_pixel_counts'], args.device)
    optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=args.lr, weight_decay=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * .1)
    best_score = -1.
    for epoch in range(1,args.epochs+1):
        loss = run_epoch(model, loaders[0], args, weights, optimizer=optimizer)
        valid = run_epoch(model, loaders[1], args, weights)
        scheduler.step()
        row = {'epoch': epoch, 'training': loss, 'validation': valid}
        report['history'].append(row)
        walk = valid['crosswalk']
        rank = valid['miou'] + .12 * (walk['iou'] or 0.) - .08 * (walk['background_fpr'] or 0.)
        if rank > best_score:
            best_score = rank
            report['selected'] = row
            checkpoint = {'model': model.state_dict(), 'encoder': encoder, 'map_sha256': data['map_sha256'],
                          'epoch': epoch, 'class_names': CLASS_NAMES, 'fit_routes': fit_info['routes'],
                          'validation_routes': val_info['routes']}
            path = args.output / 'image-segmentation.pt'
            temporary = path.with_suffix('.partial')
            torch.save(checkpoint, temporary)
            temporary.replace(path)
        atomic_json(args.output / 'progress.json', report)
        print(json.dumps({'epoch': epoch, 'train_loss': loss['loss'], 'validation_loss': valid['loss'],
                          'miou': valid['miou'], 'crosswalk_iou': walk['iou'],
                          'crosswalk_background_fpr': walk['background_fpr'],
                          'selected': report['selected']['epoch']}), flush=True)
    atomic_json(args.output / 'report.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('recordings','labels','pretrained','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--lr', type=float, default=.0012)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--warm-start', type=Path)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    flags = parser.parse_args()
    if min(flags.epochs, flags.lr, flags.batch_size, flags.threads) <= 0:
        parser.error('Epochs, learning rate, and batch size must be positive')
    train(flags)
