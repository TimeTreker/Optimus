"""Dense DINOv3 features and a small multiscale neck for calibrated cameras."""

from hashlib import file_digest
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


VARIANT = 'vit_small_patch16_dinov3.lvd1689m'
IMAGE_SIZE = (384, 216)
PATCH_SIZE = 16


def encoder_config(weights_path, finetune_blocks):
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f'DINOv3 weights are missing: {path}')
    config = {'kind': 'dinov3', 'variant': VARIANT, 'image_size': list(IMAGE_SIZE),
              'finetune_blocks': finetune_blocks}
    provenance = path.with_name('provenance.json')
    if provenance.is_file():
        recorded = json.loads(provenance.read_text())
        with path.open('rb') as weights:
            if file_digest(weights,'sha256').hexdigest() != recorded['weights_sha256']:
                raise ValueError('DINOv3 weight file differs from the published checksum')
        config['pretraining'] = recorded
    return config


class DINOv3CameraEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        from timm import create_model

        if config['variant'] != VARIANT:
            raise ValueError(f'Unsupported DINOv3 camera variant: {config["variant"]}')
        width, height = config['image_size']
        self.image_size = (width, height)
        self.cpu_bf16 = False
        self.padding = (-width % PATCH_SIZE, -height % PATCH_SIZE)
        padded_width, padded_height = width + self.padding[0], height + self.padding[1]
        self.backbone = create_model(VARIANT, pretrained=False, num_classes=0,
                                     img_size=(padded_height, padded_width))
        channels = self.backbone.num_features
        self.detail = nn.ConvTranspose2d(channels, 6, kernel_size=2, stride=2)
        self.context = nn.Conv2d(channels, 6, 1)
        self.normalize = nn.Sequential(nn.GroupNorm(4, 12), nn.SiLU())
        self.register_buffer('rgb_mean', torch.tensor([.485,.456,.406])[None,:,None,None], persistent=False)
        self.register_buffer('rgb_std', torch.tensor([.229,.224,.225])[None,:,None,None], persistent=False)
        self.register_buffer('grid_scale', torch.tensor([width/padded_width,height/padded_height]), persistent=False)
        self.finetune_blocks = config['finetune_blocks']
        if not 0 <= self.finetune_blocks <= len(self.backbone.blocks):
            raise ValueError('DINOv3 block count is outside the backbone')
        self.backbone.requires_grad_(False)
        if self.finetune_blocks:
            self.backbone.blocks[-self.finetune_blocks:].requires_grad_(True)

    def load_pretrained(self, filename):
        from safetensors.torch import load_file

        self.backbone.load_state_dict(load_file(str(filename)), strict=True)

    def projection_grid(self, grid):
        return (grid + 1) * self.grid_scale - 1

    def forward(self, rgb, *, return_semantics=False):
        if tuple(reversed(rgb.shape[-2:])) != self.image_size:
            raise ValueError(f'DINOv3 expects camera size {self.image_size}, got {rgb.shape[-2:][::-1]}')
        image = (rgb - self.rgb_mean) / self.rgb_std
        right, bottom = self.padding
        image = F.pad(image, (0,right,0,bottom), mode='replicate')
        use_bf16 = image.is_cuda or (image.device.type == 'cpu' and self.cpu_bf16)
        with torch.autocast(image.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            medium, late = self.backbone.forward_intermediates(
                image, indices=(5,11), intermediates_only=True, norm=False)
            detail = self.detail(medium)
            context = F.interpolate(self.context(late), size=detail.shape[-2:], mode='bilinear', align_corners=False)
            output = self.normalize(torch.cat((detail,context),dim=1))
        if return_semantics:
            return output.float(), late
        return output.float()
