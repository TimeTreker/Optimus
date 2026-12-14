"""Adjust crosswalk scores using paint evidence and the proposed polygon shape."""

import torch
from torch import nn
from torch.nn import functional as F

from bev_policy import conv


class CrosswalkQuality(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = float(scale)
        self.context = nn.Conv2d(48, 8, 1)
        self.score = nn.Sequential(conv(39, 24), conv(24, 24),
                                   nn.Conv2d(24, 24, 3, padding=3, dilation=3),
                                   nn.GroupNorm(4, 24), nn.SiLU(), nn.Conv2d(24, 1, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, raw, ground, shared):
        points = raw[:, 1:].unflatten(1, (8, 2))
        center = points.mean(1)
        size = points.amax(1) - points.amin(1)
        extent = (points - center[:, None]).square().mean(1).sqrt()
        proposal = torch.cat((raw[:, :1].clamp(-10., 10.) / 10., center, size, extent), dim=1)
        context = F.interpolate(self.context(shared * .35), size=ground.shape[-2:], mode='bilinear',
                                align_corners=False)
        context = F.dropout2d(context, p=.3, training=self.training)
        change = self.scale * self.score(torch.cat((ground, context, proposal), dim=1)).tanh()
        return torch.cat((raw[:, :1] + change, raw[:, 1:]), dim=1)
