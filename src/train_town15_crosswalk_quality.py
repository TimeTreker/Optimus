"""Train crosswalk confidence against decoded polygon error on verified Town15 frames."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from diagnose_town15_crosswalk_misses import distances, proposals
from grounded_traffic import GroundedTrafficHead
from town15_fit_cache import atomic_json
from traffic_vectors import CELL, ORIGIN, SIZE
from train_town15_crosswalk_geometry import geometry_metrics, load_data, weights
from train_town15_crosswalk_negatives import KIND, evaluate
from train_town15_reviewed_perception import blocks, feature_batch


def mask_at(mask, locations):
    cells = np.floor((locations - ORIGIN) / CELL).astype(int)
    inside = ((cells >= 0) & (cells < SIZE)).all(-1)
    occupied = np.zeros(len(cells), dtype=bool)
    occupied[inside] = mask[tuple(cells[inside].T)]
    return occupied


def targets(raw, references, known, hard, scale, cut):
    score, _, vertices, valid, _, _ = proposals(raw)
    locations = vertices.mean(1)
    nearby = known.ravel() | mask_at(known, locations)
    negative = hard.ravel() | mask_at(hard, locations)
    if references:
        error = distances(vertices, references).min(1)
    else:
        error = np.full(len(vertices), np.inf)
    within_reach = raw[0].ravel() >= cut - scale - 1.
    positive = valid & within_reach & (error <= .5)
    wrong = within_reach & (nearby | negative) & (~valid | (error >= .7))
    precision = np.where(positive, np.maximum(0., 1. - error / .55), 0.)
    confidence = np.where(wrong, (.5 + score) * (1. + negative), 0.)
    return np.stack((precision, confidence)).astype(np.float32).reshape(2, *SIZE)


@torch.inference_mode()
def cache_supervision(baseline, data, args, cut):
    predictions = []
    supervision = []
    for slots in blocks(data.fit, args.batch_size):
        ground, shared = feature_batch(*data.assets, slots, args.device)
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            raw = baseline(ground, shared)[KIND].float().cpu().numpy()
        predictions.append(raw)
        supervision.extend(targets(output, data.labels[i], data.known[i], data.hard[i], args.scale, cut)
                           for output, i in zip(raw, slots, strict=True))
    return np.concatenate(predictions), np.stack(supervision)


def fit_epoch(head, optimizer, data, cache, rng, args, cut):
    raw, supervision = cache
    has_positives = np.flatnonzero(supervision[:, 0].any(axis=(1, 2)))
    selected = rng.permutation(np.r_[np.arange(len(data.fit)),
                                     rng.choice(has_positives, len(has_positives) // 2, replace=True)])
    total = 0.
    for batch in blocks(selected, args.batch_size):
        ground, shared = feature_batch(*data.assets, data.fit[batch], args.device)
        reference = torch.from_numpy(raw[batch]).to(args.device)
        positive, wrong = torch.from_numpy(supervision[batch]).to(args.device).unbind(1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            logits = head(reference, ground, shared)[:, 0].float()
        positive = positive.flatten(1)
        wrong = wrong.flatten(1)
        score = logits.flatten(1) - cut
        pos_loss = (F.softplus(-score) * positive).sum() / positive.sum().clamp_min(1)
        hard_loss = (F.softplus(score) * wrong).topk(12, dim=1).values
        neg_loss = hard_loss.sum() / (hard_loss > 0).sum().clamp_min(1)
        paired = positive.any(1) & wrong.any(1)
        best_pos = score.masked_fill(positive <= 0, -40.).amax(1)
        best_wrong = score.masked_fill(wrong <= 0, -40.).amax(1)
        rank_loss = (F.softplus(.8 + best_wrong - best_pos) * paired).sum() / paired.sum().clamp_min(1)
        unknown_peak = (positive + wrong == 0) & (reference[:, 0].flatten(1) >= cut - 2.)
        drift = (score + cut - reference[:, 0].flatten(1)).square()
        preserve = (drift * unknown_peak).sum() / unknown_peak.sum().clamp_min(1)
        loss = pos_loss + 1.4 * neg_loss + .45 * rank_loss + .12 * preserve
        if not torch.isfinite(loss):
            raise ValueError('Non-finite crosswalk quality loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 3.)
        optimizer.step()
        total += float(loss.detach()) * len(batch)
    return total / len(selected)


def validation_rank(row):
    return (row['f1'] - .008 * row['direct_negative_detections'], row['matched'],
            -row['all_detections'])


def train(args):
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.manual_seed(15121)
    rng = np.random.default_rng(15121)
    source = torch.load(args.source, map_location='cpu', weights_only=True)
    if source.get('camera_crosswalk') or source.get('crosswalk_quality_scale'):
        raise ValueError('Expected the geometry-only architecture as the score baseline')
    fixed_threshold = source['thresholds'][KIND]
    cut = math.log(fixed_threshold / (1. - fixed_threshold))
    baseline = GroundedTrafficHead.from_checkpoint(source).eval().requires_grad_(False).to(args.device)
    head = GroundedTrafficHead(source['kinds'], refinement_kinds=source['refinement_kinds'],
                              geometry_refinement_kinds=source['geometry_refinement_kinds'],
                              crosswalk_quality_scale=args.scale).eval().requires_grad_(False).to(args.device)
    missing, unexpected = head.load_state_dict(source['state_dict'], strict=False)
    if unexpected or not missing or any(not key.startswith('crosswalk_quality.') for key in missing):
        raise ValueError('The new head must add only crosswalk score weights')
    args.output.mkdir(exist_ok=False)
    data = load_data(SimpleNamespace(collection=args.collection, map=args.map, positives=args.positives,
                                     negative_review=args.negatives, features=args.features), source, baseline)
    cache = cache_supervision(baseline, data, args, cut)
    values = cache[1]
    if not values[:, 0].any() or not values[:, 1].any():
        raise ValueError('The verified frames provide insufficient score supervision')
    report = {'data': data.metadata, 'threshold': fixed_threshold,
              'supervised_positive_cells': int(np.count_nonzero(values[:, 0])),
              'supervised_negative_cells': int(np.count_nonzero(values[:, 1])),
              'baseline': evaluate(baseline, data, args)[fixed_threshold], 'history': []}
    atomic_json(args.output / 'progress.json', report)
    print(json.dumps({key: value for key, value in report.items() if key != 'data'}), flush=True)
    quality = head.crosswalk_quality.requires_grad_(True)
    optimizer = torch.optim.AdamW(quality.parameters(), lr=.001, weight_decay=.005)
    strengths = (.35, .65, 1.)
    best = None
    for epoch in range(1, args.epochs + 1):
        quality.train()
        quality.scale = args.scale
        loss = fit_epoch(quality, optimizer, data, cache, rng, args, cut)
        head.eval()
        for fraction in strengths:
            quality.scale = args.scale * fraction
            metrics = evaluate(head, data, args)[fixed_threshold]
            row = {'epoch': epoch, 'scale': quality.scale, 'loss': loss, **metrics}
            report['history'].append(row)
            if best is None or validation_rank(row) > validation_rank(best[0]):
                best = row, weights(head)
        atomic_json(args.output / 'progress.json', report)
        print(json.dumps({'epoch': epoch, 'loss': loss, 'best': best[0]}), flush=True)
    if any(not torch.equal(value, best[1][key]) for key, value in source['state_dict'].items()):
        raise ValueError('Score calibration modified the frozen detector')
    head.load_state_dict(best[1])
    quality.scale = best[0]['scale']
    report['selected'] = best[0]
    report['selected_improves_internal_rank'] = validation_rank(best[0]) > validation_rank(report['baseline'])
    report['baseline_geometry'] = geometry_metrics(baseline, data, data.validation, args)
    report['selected_geometry'] = geometry_metrics(head, data, data.validation, args)
    atomic_json(args.output / 'validation.json', report)
    output = args.output / 'crosswalk-quality-head.pt'
    temporary = output.with_suffix('.partial')
    torch.save({**source, 'state_dict': best[1], 'crosswalk_quality_scale': quality.scale,
                'crosswalk_quality_epoch': best[0]['epoch']}, temporary)
    temporary.replace(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('map', 'collection', 'source', 'features', 'positives', 'negatives', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--scale', type=float, default=4.)
    arguments = parser.parse_args()
    if min(arguments.scale, arguments.epochs, arguments.batch_size) <= 0:
        parser.error('Scale, epochs and batch size must be positive')
    train(arguments)
