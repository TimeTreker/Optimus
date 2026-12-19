"""Optional late fusion for the Town15 joint model, including sub-cell detail."""
import torch
from torch import nn
from torch.nn import functional as F

from bev_policy import plane


class DetailFusion(nn.Module):
    """Keep the camera, compressed and high resolution streams distinct until readout."""
    def __init__(self, *, protected=False):
        super().__init__()
        self.high = nn.Conv2d(16, 2, 1)
        self.norm = nn.GroupNorm(14, 56, affine=False)
        self.gate = nn.Sequential(nn.Conv2d(56, 24, 1), nn.SiLU(), nn.Conv2d(24, 44, 1))
        self.mix = nn.Sequential(nn.Conv2d(112, 32, 1), nn.SiLU())
        self.fine = nn.Conv2d(32, 24, 1)
        self.shared = nn.Conv2d(32, 48, 2, stride=2)
        # Start close to the parent function, but allow gradients through every path.
        for layer in (self.gate[-1], self.fine, self.shared):
            nn.init.normal_(layer.weight, std=.002)
            nn.init.zeros_(layer.bias)
        self.protected = protected
        if protected:
            # Reproduce the original skip function exactly at update zero.
            self.register_buffer('gain', torch.tensor(.10))
            for layer in (self.shared, self.fine):
                nn.init.zeros_(layer.weight)
        x, y = plane(256)
        self.register_buffer('x', x.contiguous(), persistent=False)
        self.register_buffer('y', y.contiguous(), persistent=False)

    def encode(self, camera, native, compressed):
        hi = F.pixel_unshuffle(self.high(native), 4)
        basis = torch.cat((camera, compressed, hi), 1)
        weights = 2 * self.gate(self.norm(basis)).sigmoid()
        # Keep 4x4 sample locations distinct. Warp history in metric space before packing.
        primary = camera + .1*compressed if self.protected else camera
        return (torch.cat((primary, compressed * weights[:, :12]), 1),
                F.pixel_shuffle(hi * weights[:, 12:], 4), weights)

    def align(self, encoder, spatial, encoded, old, now, motion):
        detail, high, _ = encoded
        valid = motion.isfinite().all(1)
        odom = motion.masked_fill(~valid[:, None], 0.)
        zero = odom.new_zeros(1, 3)
        grid = encoder.motion_grid
        match = encoder.history_match
        prev, alignment = match(spatial[old], spatial[now], grid(zero), grid(odom), valid)
        def warp(v, coords):
            return match.detail(v[old], grid(zero, coords), grid(odom, coords), alignment, valid)
        before = warp(detail, (encoder.detail_x, encoder.detail_y))
        hi_before = warp(high, (self.x, self.y))
        bank = torch.cat((detail[now], F.pixel_unshuffle(high[now], 4),
                          before, F.pixel_unshuffle(hi_before, 4)), 1)
        return torch.cat((prev, spatial[now]), 1), bank

    def forward(self, shared, bank):
        # The 112-channel representation is consumed by BOTH scene and graph readouts.
        a, b = bank.chunk(2, 1)
        features = self.mix(torch.cat((self.norm(a), self.norm(b)), 1))
        if self.protected:
            skip = torch.cat((a[:, :12], b[:, :12]), 1)
            return (shared + self.gain*self.shared(features).tanh(),
                    skip + self.gain*self.fine(features).tanh())
        skip = torch.cat([v[:, :12] + .1*v[:, 12:24] for v in (a, b)], 1)
        return shared + self.shared(features), skip + self.fine(features)
