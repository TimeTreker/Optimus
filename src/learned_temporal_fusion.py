"""Use odometry as one optional proposal for sensor-driven temporal fusion."""

import torch
from torch import nn
from torch.nn import functional as F


class LearnedTemporalFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.offsets = nn.Sequential(nn.Conv2d(2 * channels, channels, 3, padding=1),
                                     nn.GroupNorm(4, channels), nn.SiLU(),
                                     nn.Conv2d(channels, 2, 3, padding=1))
        nn.init.zeros_(self.offsets[-1].weight)
        nn.init.zeros_(self.offsets[-1].bias)
        self.query = nn.Conv2d(channels, 16, 1)
        self.key = nn.Conv2d(channels, 16, 1)
        self.skip = nn.Conv2d(channels, 1, 1)

    @staticmethod
    def sample(history, grid):
        return F.grid_sample(history, grid, align_corners=False)

    def candidate(self, history, current, coarse, grid, query, available=None):
        offsets = self.offsets(torch.cat((current, coarse), dim=1)).tanh()
        height, width = history.shape[-2:]
        scale = offsets.new_tensor((4 / width, 4 / height))
        delta = offsets.permute(0, 2, 3, 1) * scale
        grid = grid + delta
        feature = self.sample(history, grid)
        score = (query * self.key(feature)).sum(dim=1) / 4
        valid = (grid.abs() <= 1).all(dim=-1)
        if available is not None:
            valid = valid & available[:, None, None]
        return feature, delta, score.masked_fill(~valid, -torch.inf)

    def forward(self, history, current, identity, prior=None, prior_available=None):
        query = self.query(current)
        raw, raw_delta, raw_score = self.candidate(history, current, history, identity, query)
        skip_score = self.skip(current)[:, 0]
        if prior is None:
            weights = torch.stack((raw_score, skip_score), dim=1).softmax(dim=1)
            return weights[:, :1] * raw, (raw_delta, None, weights)
        # The proposal shares the same matching weights but cannot change the raw candidate.
        coarse = self.sample(history, prior)
        proposed, prior_delta, prior_score = self.candidate(history, current, coarse, prior, query, prior_available)
        weights = torch.stack((raw_score, prior_score, skip_score), dim=1).softmax(dim=1)
        matched = weights[:, :1] * raw + weights[:, 1:2] * proposed
        return matched, (raw_delta, prior_delta, weights)

    def detail_sample(self, history, grid, delta, weight, available=None):
        delta = F.interpolate(delta.permute(0, 3, 1, 2), size=history.shape[-2:],
                              mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
        grid = grid + delta
        valid = (grid.abs() <= 1).all(dim=-1)
        if available is not None:
            valid = valid & available[:, None, None]
        return weight * valid[:, None] * self.sample(history, grid)

    def detail(self, history, identity, prior, alignment, prior_available):
        raw_delta, prior_delta, weights = alignment
        weights = F.interpolate(weights, size=history.shape[-2:], mode='bilinear', align_corners=False)
        matched = self.detail_sample(history, identity, raw_delta, weights[:, :1])
        if prior is not None:
            matched = matched + self.detail_sample(history, prior, prior_delta, weights[:, 1:2], prior_available)
        return matched


def perturb_odometry(motion, strength):
    """Corrupt or drop the odometry proposal without changing the targets."""
    noise = torch.randn_like(motion) * motion.new_tensor((.45, .45, .04)) * strength
    draws = torch.rand((len(motion), 1), device=motion.device)
    noise = noise * torch.where(draws < .15, 4., 1.)
    return (motion + noise).masked_fill(draws > .55, torch.nan)
