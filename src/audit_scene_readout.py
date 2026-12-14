"""CPU diagnostic on the original development images. No training or threshold fitting."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.spatial import cKDTree

from export_road_context import RoadContext
from image_semantics import ImageSegmentationHead
from prepare_town15_segmentation_targets import lane_quads
from rare_image_semantics import blend_rare_logits, refine_pixels, restrict_signals
from train_scene_pixels import PixelFrames
from train_temporal_scene import weights
from train_town15_image_segmentation import metrics
from town15_scene_targets import read


@torch.inference_mode()
def main():
    torch.set_num_threads(10)
    base = Path('/out')
    inventory = read(base/'inventory.json')
    checkpoint = weights(base/'pixels'/'best.pt')
    context = RoadContext(Path('/maps/Town15.xodr').read_text())
    assert context.map_sha256 == inventory['map_sha256'] == checkpoint['map_sha256']
    rig = read(Path('/cache/manifest.json'))['sensor_rig']
    lanes, stripes = lane_quads(context)
    geometry = lanes, cKDTree(lanes.mean(1)[:, :2]), stripes, cKDTree(stripes.mean(1)[:, :2])
    rows = inventory['pixel_validation']
    assert [item['route'] for item in rows] == checkpoint['scene_validation_routes']
    ds = PixelFrames(rows, rig, geometry, 0)
    model = ImageSegmentationHead.from_checkpoint(checkpoint).eval()
    model.encoder.cpu_bf16 = True
    model.to(memory_format=torch.channels_last)
    names = ['current', 'decoder_only', 'decoder_signal_refined_lines', 'refined_signal_decoder_lines']
    conf = {n: torch.zeros(289, dtype=torch.long) for n in names}
    loader = DataLoader(ds, batch_size=8, num_workers=4, prefetch_factor=2)
    images_with_signal = 0
    for step, (rgb, y) in enumerate(loader):
        rgb = rgb.contiguous(memory_format=torch.channels_last).float() / 255.
        with torch.autocast('cpu', dtype=torch.bfloat16):
            main_scores, _ = model.decoder(rgb, *model.encode(rgb))
            detail = refine_pixels(model.rare_pixels, rgb, model.signal_refiner)
            detail = restrict_signals(detail, rgb, model.signal_support_mode)
            current = blend_rare_logits(main_scores, detail, model.rare_thresholds)
        main_scores = main_scores.float()
        images_with_signal += int((y == 6).flatten(1).any(1).sum())
        valid = y != 255
        targets = y[valid].long() * 17
        # Use the same 15 non-rare classes as the common score reference.
        for name in names:
            if name == 'current':
                scores = current
            elif name == 'decoder_only':
                scores = main_scores
            else:
                scores = current.clone()
                idx = 6 if name == 'decoder_signal_refined_lines' else 14
                scores[:, idx] = main_scores[:, idx]
            conf[name] += torch.bincount(targets + scores.argmax(1)[valid], minlength=289)
        if step % 25 == 0:
            print('images processed:', (step + 1) * 8, flush=True)
    report = dict(epoch=checkpoint['scene_epoch'], images=len(ds), images_with_signal=images_with_signal,
                  thresholds=model.rare_thresholds, signal_mode=model.signal_support_mode, metrics={})
    for name, values in conf.items():
        matrix = values.reshape(17, 17).numpy()
        summary = metrics(matrix, (0, 0, 0, 0))
        summary.pop('crosswalk')
        for k, label in [(6, '交通灯'), (14, '道路标线')]:
            row = summary['per_class'][label]
            row['precision'] = float(matrix[k,k] / max(1, row['predicted_pixels']))
            row['recall'] = float(matrix[k,k] / max(1, row['target_pixels']))
        report['metrics'][name] = summary
        print(name, summary['miou'], summary['per_class']['交通灯'], summary['per_class']['道路标线'])
    Path('/results/readout.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
