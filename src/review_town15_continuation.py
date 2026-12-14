"""Compare continued Town15 branches with the last verified model before promoting them."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import torch
from torch.utils.data import DataLoader

from export_town15_rare_pixels import heldout_samples, interactive, montage, predict, validation_samples
from export_town15_image_segmentation import typography
from image_semantics import ImageSegmentationHead
from rare_image_semantics import RARE_NAMES, RarePixelRefiner
from town15_fit_cache import atomic_json
from train_town15_rare_pixels import Validation, image_tensor, statistics


def load_refiner(weights):
    model = RarePixelRefiner().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(weights)
    return model


def accumulate(scores, labels, cuts, bins, hist):
    buckets = torch.bucketize(scores.contiguous().flatten(), cuts, right=True)
    count = torch.bincount(buckets + labels.long().flatten() * bins, minlength=bins * 3)
    hist += count.reshape(3, bins)[1:]


@torch.inference_mode()
def select(args, valid, prior, initial, proposal):
    choices = ([n / 100 for n in range(30, 96)] + [.97, .98, .99],
               [.92, .94, .96, .97, .975, .98, .985, .988, .99, .992, .994, .996, .998, .999])
    limits = [torch.tensor(cuts).logit() for cuts in choices]
    old_cuts = torch.tensor(prior['thresholds']).logit()
    counts = [len(cuts) + 1 for cuts in choices]
    after = [torch.zeros((2, count), dtype=torch.long) for count in counts]
    before = [torch.zeros((2, 2), dtype=torch.long) for _ in choices]
    validation = DataLoader(Validation(valid, args.pack), batch_size=20, num_workers=4)
    for images, packed in validation:
        rgb = image_tensor(images, 'cpu')
        with torch.autocast('cpu', dtype=torch.bfloat16):
            old = [model(rgb)[:, kind].float() for kind, model in enumerate(initial)]
            new = [model(rgb)[:, kind].float() for kind, model in enumerate(proposal)]
        for index, labels in enumerate((packed & 3, packed >> 2)):
            competitor = (old[1 - index] - old_cuts[1 - index]).relu()
            accumulate(old[index] - competitor, labels, old_cuts[index:index + 1], 2, before[index])
            accumulate(new[index] - competitor, labels, limits[index], counts[index], after[index])
    result = []
    for index, cuts in enumerate(choices):
        negatives, positives = before[index]
        baseline = statistics((positives[1], negatives[1], positives[0], negatives[0]))
        negatives, positives = after[index].flip(1).cumsum(1).flip(1)
        candidates = []
        for level, cut in enumerate(cuts, 1):
            tp, fp = positives[level], negatives[level]
            candidates.append({'cut': cut, **statistics((tp, fp, positives[0] - tp, negatives[0] - fp))})
        # Prioritize recovering signal masks and keep the accepted lane precision.
        score_key = ('recall', 'precision')[index]
        tolerance = (0., .003)[index]
        eligible = [row for row in candidates if row[score_key] >= baseline[score_key] - tolerance]
        best = max(eligible, key=lambda row: row['f1'], default=None)
        use_proposal = best is not None and best['f1'] > baseline['f1'] + .001
        result.append({'prior': {'cut': prior['thresholds'][index], **baseline}, 'continued': best,
                       'best_without_constraint': max(candidates, key=lambda row: row['f1']),
                       'use_continued': use_proposal, 'sweep': candidates})
    return result


def curve_plot(signal, lane, decisions, output):
    typography()
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.6))
    fig.subplots_adjust(top=.79, bottom=.10, left=.09, right=.97, hspace=.52, wspace=.26)
    fig.text(.09, .936, 'Town15 续训结果', size=23, weight='bold')
    fig.text(.09, .87, f'灯头追加 {len(signal["history"])} 轮 · 标线追加 {len(lane["history"])} 轮',
             size=11, color='#50677b')
    histories = (
        [(row['signal_specialist_epoch'], row['training_loss'], row['iou']) for row in signal['history']],
        [(row['epoch'], row['training']['loss'], row['validation']['classes'][RARE_NAMES[1]]['iou'])
         for row in lane['history']],
    )
    for column, (caption, history, decision) in enumerate(zip(RARE_NAMES, histories, decisions, strict=True)):
        x, loss, iou = zip(*history)
        for ax in axes[:, column]:
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#e4edf4')
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_xlabel('续训轮次')
        loss_title = ('灯头训练损失', '标线续训的联合损失')[column]
        axes[0, column].set_title(loss_title, loc='left', weight='bold')
        axes[0, column].plot(x, loss, color='#1c786a', marker='o', linewidth=1.8)
        ax = axes[1, column]
        ax.set_title(caption + '验证 IoU', loc='left', weight='bold')
        ax.axhline(decision['prior']['iou'], color='#849aaa', linestyle='--', label='续训前')
        ax.plot(x, iou, color='#a84f22', marker='o', linewidth=1.8, label='续训候选')
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.legend(frameon=False, loc='best')
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main(args):
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    initial = torch.load(args.initial, map_location='cpu', weights_only=True)
    prior = initial['rare_refinement']
    signal = torch.load(args.signal / 'specialist.pt', map_location='cpu', weights_only=True)
    lane = torch.load(args.lane / 'refiner.pt', map_location='cpu', weights_only=True)
    signal_report = json.loads((args.signal / 'report.json').read_text())
    lane_report = json.loads((args.lane / 'report.json').read_text())
    lock = json.loads(args.lock.read_text())
    plan = json.loads(args.plan.read_text())
    manifest = json.loads((args.pack / 'manifest.json').read_text())
    if (len({obj['map_sha256'] for obj in (initial, prior, signal, lane, lock, plan, manifest)}) != 1
            or sorted(lock['sites']) != sorted(manifest['frozen_sites_verified'])
            or prior['signal_support_mode'] != 'raw'):
        raise ValueError('The continuation must match the previous Town15 release and split')
    original = [load_refiner(prior[key]) for key in ('signal_weights', 'weights')]
    candidates = [load_refiner(checkpoint['weights']) for checkpoint in (signal, lane)]
    valid = manifest['validation']
    decisions = select(args, valid, prior, original, candidates)
    selected = [candidates[index] if row['use_continued'] else original[index] for index, row in enumerate(decisions)]
    cuts = tuple(row['continued']['cut'] if row['use_continued'] else row['prior']['cut'] for row in decisions)
    epochs = [checkpoint['epoch'] if row['use_continued'] else 0
              for checkpoint, row in zip((signal, lane), decisions, strict=True)]
    print(json.dumps({'selected_continuation_epochs': epochs, 'thresholds': cuts,
                      'choices': [{k: v for k, v in row.items() if k != 'sweep'} for row in decisions]}), flush=True)
    args.output.mkdir(exist_ok=False)
    root = args.output
    base = ImageSegmentationHead.from_checkpoint(initial).eval()
    base.encoder.cpu_bf16 = True
    chosen = set(validation_samples(valid, plan))
    scores, examples = predict(base, selected[1], selected[0], cuts, 'raw', valid, args, chosen, annotated=True)
    frozen = heldout_samples(args.heldout, lock)
    _, replay = predict(base, selected[1], selected[0], cuts, 'raw', frozen, args, set(range(len(frozen))), annotated=False)
    training = json.loads((args.pack / 'training-examples.json').read_text())
    _, fit = predict(base, selected[1], selected[0], cuts, 'raw', training, args, set(range(len(training))), annotated=True)
    curve_plot(signal_report, lane_report, decisions, args.curves)
    montage(examples[:6], args.validation_masks)
    montage([row for source, row in zip(frozen, replay, strict=True) if source['panel']], args.frozen_masks)
    description = ' · '.join(f'{name}采用续训第 {epoch} 轮' if epoch else f'{name}沿用上一版'
                             for name, epoch in zip(RARE_NAMES, epochs, strict=True))
    interactive(replay, examples, fit, args.viewer, prior['epoch'], scores, args.curves.name, description)
    if any(epochs):
        refinement = {**prior, 'signal_weights': selected[0].state_dict(), 'weights': selected[1].state_dict(),
                      'thresholds': cuts, 'continuation_epochs': dict(zip(RARE_NAMES, epochs, strict=True))}
        torch.save({**initial, 'rare_refinement': refinement}, root / 'image-segmentation.pt')
    result = {'selected_epochs': dict(zip(RARE_NAMES, epochs, strict=True)),
              'thresholds': dict(zip(RARE_NAMES, cuts, strict=True)),
              'scores': scores, 'selection': dict(zip(RARE_NAMES, decisions, strict=True)),
              'validation_views': len(valid), 'frozen_views_exhibited': len(replay), 'frozen_sites': sorted(lock['sites'])}
    atomic_json(root / 'comparison.json', result)
    print(json.dumps({'scores': scores, 'frozen_views_exhibited': len(replay)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('initial', 'signal', 'lane', 'pack', 'plan', 'lock', 'heldout', 'output', 'curves',
                 'validation-masks', 'frozen-masks', 'viewer'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--threads', default=20, type=int)
    parser.add_argument('--batch-size', default=16, type=int)
    parser.set_defaults(device='cpu')
    main(parser.parse_args())
