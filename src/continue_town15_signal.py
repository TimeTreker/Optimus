"""Continue the published Town15 signal branch and select on the reserved junctions."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader

from rare_image_semantics import RarePixelRefiner
from town15_fit_cache import atomic_json
from train_town15_rare_pixels import Patches, Validation, image_tensor, statistics


def augment(rgb, target):
    count = len(rgb)
    transform = torch.zeros((count, 2, 3))
    scale = .78 + .49 * torch.rand(count)
    transform[:, 0, 0] = scale * torch.where(torch.rand(count) < .5, -1., 1.)
    transform[:, 1, 1] = scale
    transform[:, :, 2] = .17 * (torch.rand(count, 2) - .5)
    grid = F.affine_grid(transform, rgb.shape, align_corners=False)
    rgb = F.grid_sample(rgb, grid, padding_mode='border', align_corners=False)
    target = F.grid_sample(target[:, None].float(), grid, mode='nearest', align_corners=False)[:, 0]
    gain = .78 + .44 * torch.rand(count, 1, 1, 1)
    tint = .94 + .12 * torch.rand(count, 3, 1, 1)
    contrast = .82 + .36 * torch.rand(count, 1, 1, 1)
    rgb = ((rgb - .5) * contrast + .5) * gain * tint
    return rgb.clamp_(0, 1).contiguous(memory_format=torch.channels_last), target


def teach(model, steps, positive, negative, positive_indices, rng, optimizer, positive_weights=None):
    model.train()
    losses = []
    for selected in np.array_split(rng.permutation(len(negative)), steps):
        examples = [negative[index] for index in selected]
        examples.extend(positive[index] for index in rng.choice(positive_indices, 32, replace=True, p=positive_weights))
        image, packed = (torch.from_numpy(np.stack(values)) for values in zip(*examples))
        rgb, target = augment(image_tensor(image, 'cpu'), packed & 3)
        fg, bg = target == 2, target == 1
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            score = model(rgb)[:, 0].float()
        prob = score.sigmoid()
        positive_loss = F.softplus(-score) * (1 - prob).square() * fg
        recall_loss = positive_loss.sum() / fg.sum().clamp_min(1)
        if positive_weights is not None:
            # Equal weight per crop keeps a few large nearby heads from dominating the positives.
            area = fg.sum((1, 2))
            masked = positive_loss.sum((1, 2)) / area.clamp_min(1)
            recall_loss = .5 * recall_loss + .5 * masked.sum() / (area > 0).sum().clamp_min(1)
        overlap = (2 * (prob * fg).sum() + 1) / ((prob * (fg | bg)).sum() + fg.sum() + 1)
        hard = score.masked_fill(~bg, -20).flatten(1).topk(64, dim=1, sorted=False).values
        reject_loss = (F.softplus(hard) * hard.sigmoid().square()).mean()
        loss = recall_loss + 1.15 * reject_loss + .25 * (1 - overlap)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss during traffic-light continuation')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


@torch.inference_mode()
def score_junctions(model, loader, cuts):
    model.eval()
    limits = torch.tensor(cuts).logit()
    bins = len(cuts) + 1
    hist = torch.zeros((2, bins), dtype=torch.long)
    for image, packed in loader:
        with torch.autocast('cpu', dtype=torch.bfloat16):
            values = model(image_tensor(image, 'cpu'))[:, 0].float()
        labels = (packed & 3).flatten()
        buckets = torch.bucketize(values.contiguous().flatten(), limits, right=True)
        counts = torch.bincount(buckets + labels.long() * bins, minlength=3 * bins)
        hist += counts.reshape(3, bins)[1:]
    negatives, positives = hist.flip(1).cumsum(1).flip(1)
    rows = []
    for index, cut in enumerate(cuts, 1):
        tp, fp = positives[index], negatives[index]
        rows.append({'cut': cut, **statistics((tp, fp, positives[0] - tp, negatives[0] - fp))})
    return rows


def save(candidate, config, output):
    temporary = output.with_suffix('.partial')
    torch.save({**config, 'weights': candidate.state_dict()}, temporary)
    temporary.replace(output)


def lens_supported(sample):
    image, packed = sample
    foreground = (packed & 3) == 2
    if foreground.sum() < 6:
        return False
    _, groups, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8), connectivity=8)
    main = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    x, y, width, height, area = stats[main]
    if height < 5 or width > height * .9:
        return False
    roi = np.s_[y:y + height, x:x + width]
    red, green, blue = image[:, roi[0], roi[1]].astype(np.float32)
    pixel = groups[roi] == main
    row, column = np.indices(pixel.shape)
    vivid_red = (red > 114) & (red - green > 34) & (red - blue > 34) & (row < height * .66)
    vivid_green = (green > 94) & (green - red > 24) & (green - blue > 23) & (row > height * .28)
    amber = ((red > 147) & (green > 102) & (red - blue > 51) & (green - blue > 33)
             & (red - green < 105) & (row > height * .17) & (row < height * .77))
    lens = pixel & (vivid_red | vivid_green | amber) & (abs(column - (width - 1) / 2) < max(1.2, .39 * width))
    dark = pixel & ((red + green + blue) / 3 < 125) & ~lens
    return (max(1., area * .006) <= lens.sum() <= max(3., area * .30)) and dark.sum() >= area * .38


def main(args):
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    torch.manual_seed(8669)
    rng = np.random.default_rng(8669)
    dataset = json.loads((args.pack / 'manifest.json').read_text())
    prior = torch.load(args.initial, map_location='cpu', weights_only=True)['rare_refinement']
    mining = json.loads((args.hard_negatives / 'report.json').read_text())
    mining_model = torch.load(args.hard_negatives / 'specialist.pt', map_location='cpu', weights_only=True)
    if (dataset['map_sha256'] != prior['map_sha256'] or mining_model['map_sha256'] != prior['map_sha256']
            or len(dataset['frozen_sites_verified']) != 6 or prior['signal_support_mode'] != 'raw'):
        raise ValueError('Continuation requires the verified Town15 data and the published raw signal branch')

    shape = dataset['patch_shape']
    usage = dataset['usage']
    patch_counts = np.load(args.pack / 'training-positive.npy', allow_pickle=False)
    samples = Patches(args.pack / 'training.bin', (len(patch_counts), *shape))
    count = mining['hard_negative_patches']
    negative = Patches(args.hard_negatives / 'signal-negatives.bin', (count, *shape))
    positive_indices = np.flatnonzero(patch_counts[:, 0] >= 3)
    weights, extra_count = None, 0
    if args.extra_positives is not None:
        extra = json.loads((args.extra_positives / 'report.json').read_text())
        if (extra['map_sha256'] != prior['map_sha256'] or extra['patch_shape'] != shape
                or extra['frozen_sites_verified'] != dataset['frozen_sites_verified'] or extra['minimum_to_reserved_m'] < 90):
            raise ValueError('Additional training crops must use the same isolated Town15 split')
        extra_area = np.load(args.extra_positives / 'areas.npy', allow_pickle=False)
        extra_count = len(extra_area)
        extra_samples = Patches(args.extra_positives / 'positives.bin', (extra_count, *shape))
        extra_indices = np.arange(extra_count)
        if args.strict_positive:
            positive_indices = np.asarray([index for index in positive_indices if lens_supported(samples[index])], dtype=int)
            extra_indices = np.asarray([index for index in extra_indices if lens_supported(extra_samples[index])], dtype=int)
        if not len(positive_indices) or not len(extra_indices):
            raise ValueError('Expected positive traffic-light crops in both training sources')
        samples = ConcatDataset([samples, extra_samples])
        extra_count = len(extra_indices)
        weights = np.r_[np.full(len(positive_indices), .45 / len(positive_indices)), np.full(extra_count, .55 / extra_count)]
        positive_indices = np.r_[positive_indices, len(patch_counts) + extra_indices]
    validation = DataLoader(Validation(dataset['validation'], args.pack), batch_size=20, num_workers=4,
                            persistent_workers=True)
    clean = RarePixelRefiner().to(memory_format=torch.channels_last)
    clean.load_state_dict(prior['signal_weights'])
    optimizer = torch.optim.AdamW(clean.parameters(), lr=args.learning_rate, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.learning_rate / 4)
    args.output.mkdir()
    original_cut = prior['thresholds'][0]
    cuts = sorted(set(np.round(np.linspace(.30, .95, 66), 3).tolist() + [original_cut, .96, .97, .98, .99]))
    baseline = next(row for row in score_junctions(clean, validation, cuts) if row['cut'] == original_cut)
    metadata = {'map_sha256': prior['map_sha256'], 'init_epoch': prior['signal_init_epoch'],
                'frozen_sites_verified': dataset['frozen_sites_verified'], 'training_frames': usage['training_frames'],
                'validation_views': len(validation.dataset), 'hard_negative_patches': count,
                'additional_positive_patches': extra_count, 'positive_patches': len(positive_indices),
                'strict_positive': args.strict_positive}
    report = {**metadata, 'baseline': baseline, 'history': [], 'selected': {'signal_specialist_epoch': 0, **baseline}}
    atomic_json(args.output / 'progress.json', report)
    print(json.dumps({'baseline': baseline, 'additional_positive_patches': extra_count,
                      'positive_patches': len(positive_indices)}), flush=True)
    save(clean, {**metadata, 'epoch': 0, 'cut': original_cut}, args.output / 'specialist.pt')
    best = baseline['f1']
    best_experiment = -1.
    for number in range(1, args.epochs + 1):
        loss = teach(clean, math.ceil(count / 48), samples, negative, positive_indices, rng, optimizer, weights)
        schedule.step()
        rows = score_junctions(clean, validation, cuts)
        eligible = rows if weights is None else [row for row in rows if row['precision'] >= baseline['precision'] - .01
                                                 and row['recall'] >= baseline['recall']]
        chosen = max(eligible or rows, key=lambda row: (row['f1'], row['recall']))
        row = {'signal_specialist_epoch': number, 'training_loss': loss, **chosen}
        report['history'].append(row)
        if row['f1'] > best_experiment:
            best_experiment = row['f1']
            save(clean, {**metadata, 'epoch': number, 'cut': row['cut']}, args.output / 'experiment.pt')
        if eligible and row['f1'] > best:
            report['selected'] = row
            save(clean, {**metadata, 'epoch': number, 'cut': row['cut']}, args.output / 'specialist.pt')
            best = row['f1']
        atomic_json(args.output / 'progress.json', report)
        print(json.dumps({**row, 'best_epoch': report['selected']['signal_specialist_epoch']}), flush=True)
    atomic_json(args.output / 'report.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('initial', 'pack', 'hard-negatives', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--epochs', default=8, type=int)
    parser.add_argument('--threads', default=20, type=int)
    parser.add_argument('--learning-rate', default=.00012, type=float)
    parser.add_argument('--extra-positives', type=Path)
    parser.add_argument('--strict-positive', action='store_true')
    main(parser.parse_args())
