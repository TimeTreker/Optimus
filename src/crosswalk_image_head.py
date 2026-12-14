"""Camera-frame crosswalk segmentation and a sensor-aligned BEV residual."""

from base64 import b64encode
from io import BytesIO

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from bev_policy import conv


class CrosswalkImageHead(nn.Module):
    """Use half-resolution detail and larger image context for the same paint region."""

    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(conv(3, 16, 2), conv(16, 24))
        self.context = nn.Sequential(conv(24, 32, 2), conv(32, 48, 2), conv(48, 48),
                                     nn.Conv2d(48, 48, 3, padding=2, dilation=2),
                                     nn.GroupNorm(4, 48), nn.SiLU())
        self.merge = nn.Sequential(conv(72, 32), conv(32, 24), nn.Conv2d(24, 1, 1))
        nn.init.constant_(self.merge[-1].bias, -2.)

    def forward(self, rgb):
        detail = self.detail(rgb.float() / 255.)
        context = F.interpolate(self.context(detail), size=detail.shape[-2:], mode='bilinear', align_corners=False)
        return self.merge(torch.cat((detail, context), dim=1))


class CrosswalkImageResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.view = CrosswalkImageHead()
        self.context = nn.Conv2d(48, 12, 1)
        self.fit = nn.Sequential(conv(44, 32), nn.Conv2d(32, 40, 3, padding=2, dilation=2), nn.GroupNorm(4, 40),
                                 nn.SiLU(), nn.Conv2d(40, 40, 3, padding=4, dilation=4), nn.GroupNorm(4, 40),
                                 nn.SiLU(), nn.Conv2d(40, 17, 1))
        nn.init.zeros_(self.fit[-1].weight)
        nn.init.zeros_(self.fit[-1].bias)

    def forward(self, evidence, shared):
        coarse = F.interpolate(self.context(shared), size=evidence.shape[-2:], mode='bilinear', align_corners=False)
        return self.fit(torch.cat((evidence, coarse), dim=1))


def camera_mask_overlay(probability):
    """Encode a translucent preview on the original camera image."""
    result = np.empty((*probability.shape, 4), dtype=np.uint8)
    result[..., :3] = (0, 201, 161)
    result[..., 3] = np.where(probability >= .5, np.round(62 + 102 * (probability - .5)), 0).astype(np.uint8)
    with BytesIO() as stream:
        Image.fromarray(result).save(stream, format='PNG')
        return 'data:image/png;base64,' + b64encode(stream.getvalue()).decode('ascii')
