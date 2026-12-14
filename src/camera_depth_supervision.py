"""Train camera tokens on pixel-aligned CARLA depth, separately from BEV inference."""

from hashlib import file_digest
import json

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from learned_camera_lift import DIM, IMAGE_TOKENS, RAW_IMAGE_SIZE


DEPTH_GRID = tuple(2 * length for length in IMAGE_TOKENS)
DEPTH_RANGE_M = (.75, 48.)


def depth_recordings(directories, allowed_sites, map_sha256):
    images, depths, valid, records = [], [], [], []
    seen_rgb = set()
    for directory in directories:
        manifest = json.loads((directory/'manifest.json').read_text())
        if (manifest.get('schema') != 'town15-traffic-supervision/v1' or
                manifest.get('map_sha256') != map_sha256 or not manifest.get('map', '').endswith('/Town15')):
            raise ValueError(f'Unexpected depth capture: {directory}')
        for frame in manifest['frames']:
            if frame['site'] not in allowed_sites or frame['split'] != 'train':
                raise ValueError(f'Depth frame is outside the training sites: {frame["site"]}')
            for camera, paths in frame['files'].items():
                rgb_path = directory/paths['rgb']
                with rgb_path.open('rb') as stream:
                    digest = file_digest(stream, 'sha256').hexdigest()
                if digest in seen_rgb:
                    continue
                seen_rgb.add(digest)
                with Image.open(rgb_path) as image:
                    if image.size != RAW_IMAGE_SIZE:
                        raise ValueError(f'Unexpected RGB dimensions: {rgb_path}')
                    rgb = np.asarray(image.convert('RGB')).transpose(2, 0, 1).copy()
                metres = torch.from_numpy(np.load(directory/paths['depth'], allow_pickle=False)).float()
                if metres.shape != RAW_IMAGE_SIZE[::-1] or not metres.isfinite().all():
                    raise ValueError(f'Depth and RGB dimensions or values disagree: {rgb_path}')
                keep = (metres >= DEPTH_RANGE_M[0]) & (metres <= DEPTH_RANGE_M[1])
                log_depth = metres.clamp_min(DEPTH_RANGE_M[0]).log() * keep
                support = F.adaptive_avg_pool2d(keep.float()[None], DEPTH_GRID)
                target = F.adaptive_avg_pool2d(log_depth[None], DEPTH_GRID) / support.clamp_min(.001)
                if not (support >= .60).any():
                    continue
                images.append(torch.from_numpy(rgb))
                depths.append(target)
                valid.append(support >= .60)
                records.append({'capture':str(directory), 'site':frame['site'], 'frame':frame['frame'], 'camera':camera})
    if not records:
        raise ValueError('No train-only RGB/depth pairs with valid near-field targets')
    dataset = TensorDataset(torch.stack(images), torch.stack(depths), torch.stack(valid))
    return dataset, records


class CameraDepthHead(nn.Sequential):
    def __init__(self):
        output = nn.Conv2d(32, 4, 1)
        nn.init.constant_(output.bias, 2.5)
        super().__init__(nn.Conv2d(DIM, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
                         output, nn.PixelShuffle(2))

    def supervision(self, model, pixels, target, valid):
        images = pixels.float() / 255
        shared = model.camera_lift.image_grid(images, model.encode_camera_images(images))
        prediction = self(shared)
        loss = F.smooth_l1_loss(prediction, target, reduction='none', beta=.20)
        return (loss * valid).sum() / valid.sum().clamp_min(1)
