"""Compare lamp recovery experiments at the published segmentation decision point."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from image_semantics import ImageSegmentationHead
from rare_image_semantics import RARE_CLASS_IDS, blend_rare_logits, refine_pixels
from review_town15_continuation import load_refiner
from town15_fit_cache import atomic_json
from train_town15_rare_pixels import Validation, image_tensor, statistics


def trials(paths, prior):
    for path in paths:
        name = path.name
        for version, role in (('specialist.pt', name), ('experiment.pt', name + '-experiment')):
            file = path / version
            if not file.is_file():
                continue
            checkpoint = torch.load(file, map_location='cpu', weights_only=True)
            if checkpoint['map_sha256'] != prior['map_sha256']:
                raise ValueError(f'{role} belongs to another map')
            if checkpoint['epoch'] == 0:
                continue
            yield role, checkpoint, checkpoint['cut']
            if version == 'specialist.pt':
                break


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    model = torch.load(args.model, map_location='cpu', weights_only=True)
    old = model['rare_refinement']
    manifest = json.loads((args.pack / 'manifest.json').read_text())
    if old['map_sha256'] != manifest['map_sha256'] or len(manifest['frozen_sites_verified']) != 6:
        raise ValueError('Recovered signals must be scored on the unchanged Town15 split')

    initial = ImageSegmentationHead.from_checkpoint(model).eval()
    initial.encoder.cpu_bf16 = True
    lamp, lane = (load_refiner(old[key]) for key in ('signal_weights', 'weights'))
    candidates = dict((name, (checkpoint, cut)) for name, checkpoint, cut in trials(args.fit, old))
    alternatives = {name: load_refiner(checkpoint['weights']) for name, (checkpoint, _) in candidates.items()}
    cuts = {'published': old['thresholds'][0], 'published_low': .50,
            **{name: cut for name, (_, cut) in candidates.items()}}
    validation = Validation(manifest['validation'], args.pack)
    totals = {name: np.zeros(4, dtype=np.int64) for name in cuts}
    processed = 0
    for image, packed in DataLoader(validation, batch_size=16, num_workers=4):
        rgb = image_tensor(image, 'cpu')
        with torch.autocast('cpu', dtype=torch.bfloat16):
            logits, _ = initial.decoder(rgb, *initial.encode(rgb))
            published = refine_pixels(lane, rgb, lamp)
            scores = {name: torch.stack((alternative(rgb)[:, 0], published[:, 1]), dim=1)
                      for name, alternative in alternatives.items()}
        labels = packed.numpy() & 3
        fg, bg = labels == 2, labels == 1
        for name, cut in cuts.items():
            result = blend_rare_logits(logits, scores.get(name, published), (cut, old['thresholds'][1]))
            guess = (result.argmax(1) == RARE_CLASS_IDS[0]).numpy()
            totals[name] += (np.count_nonzero(guess & fg), np.count_nonzero(guess & bg),
                             np.count_nonzero(~guess & fg), np.count_nonzero(~guess & bg))
        processed += len(image)
        if processed // 500 > (processed - len(image)) // 500:
            print(json.dumps({'validation_views': processed}), flush=True)

    measures = {name: {'cut': cuts[name], **statistics(total)} for name, total in totals.items()}
    baseline = measures['published']
    eligible = [name for name in candidates if measures[name]['f1'] > baseline['f1'] + .001
                and measures[name]['recall'] >= baseline['recall']
                and measures[name]['precision'] >= baseline['precision'] - .01]
    selected = max(eligible, key=lambda name: measures[name]['f1'], default=None)
    shown = selected or max(candidates, key=lambda name: measures[name]['f1'], default=None)
    args.output.mkdir()
    if shown is not None:
        checkpoint, cut = candidates[shown]
        rare = {**old, 'signal_weights': checkpoint['weights'], 'thresholds': (cut, old['thresholds'][1]),
                'recovery_epoch': checkpoint['epoch'], 'recovery_source': shown}
        file = 'image-segmentation.pt' if selected else 'experimental-image-segmentation.pt'
        torch.save({**model, 'rare_refinement': rare}, args.output / file)
    result = {'validation_views': len(validation), 'frozen_sites': manifest['frozen_sites_verified'],
              'scores': measures, 'selected': selected, 'shown': shown,
              'epochs': {name: checkpoint['epoch'] for name, (checkpoint, _) in candidates.items()}}
    atomic_json(args.output / 'comparison.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'pack', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--fit', type=Path, nargs='+', required=True)
    parser.add_argument('--threads', type=int, default=24)
    evaluate(parser.parse_args())
