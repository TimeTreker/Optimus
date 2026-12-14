"""Sample around calibrated ground reference points for the marking-head experiment."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from learned_camera_lift import DETAIL_IMAGE_TOKENS, HEADS, FineMarkingAttention, RAW_IMAGE_SIZE


def ground_references(points, camera):
    """Project ego-frame ground points into normalized image coordinates."""
    available = camera.isfinite().all(-1)
    camera = torch.where(available[..., None], camera, 0.)
    yaw, pitch, roll = camera[..., 3:6].unbind(-1)
    cy, sy, cp, sp = yaw.cos(), yaw.sin(), pitch.cos(), pitch.sin()
    forward = torch.stack((cy * cp, sy * cp, sp), -1)
    right = torch.stack((-sy, cy, torch.zeros_like(sy)), -1)
    up = torch.linalg.cross(forward, right)
    c, s = roll.cos()[..., None], roll.sin()[..., None]
    horizontal = c * right + s * up
    vertical = c * up - s * right
    relative = points - camera[..., None, :3]
    depth = (relative * forward[..., None, :]).sum(-1)
    scale = depth.clamp_min(.5) * (camera[..., 6:7].clamp(.35, 2.7) * .5).tan()
    aspect = RAW_IMAGE_SIZE[0] / RAW_IMAGE_SIZE[1]
    u = (relative * horizontal[..., None, :]).sum(-1) / scale + camera[..., 7:8]
    v = -(relative * vertical[..., None, :]).sum(-1) / scale * aspect + camera[..., 8:9]
    return torch.stack((u, v), -1), available[..., None] & (depth > .5)


class MarkingSamplingAttention(FineMarkingAttention):
    """Use the same feature and output projections for global and reference attention."""

    def __init__(self, views, reference_points=None):
        super().__init__(views)
        self.views = views
        if reference_points is not None:
            self.register_buffer('reference_points', reference_points, persistent=False)
            self.register_buffer('pattern', torch.tensor([[0., 0.], [-2., 0.], [2., 0.],
                                                           [0., -2.], [0., 2.]]), persistent=False)
            self.offsets = nn.Linear(32, views * len(self.pattern) * 2)
            nn.init.zeros_(self.offsets.weight)
            nn.init.zeros_(self.offsets.bias)
        else:
            self.offsets = None

    def forward(self, scene, fine, camera):
        batch, _, height, width = scene.shape
        with torch.autocast(scene.device.type, dtype=torch.bfloat16, enabled=scene.is_cuda):
            spatial = self.image(fine.flatten(0, 1)).flatten(2).transpose(1, 2)
            spatial = spatial.reshape(batch, self.views, -1, spatial.shape[-1])
            tokens = self.image_norm(spatial + self.position + self.view_embedding)
            query = self.query_norm(self.query(scene).flatten(2).transpose(1, 2))
            if self.offsets is not None:
                attended, valid = self.reference_attention(query, tokens, camera)
            else:
                tokens = tokens.flatten(1, 2)
                attended, _ = self.attention(query, tokens, tokens, need_weights=False)
            residual = self.output(attended.transpose(1, 2).reshape(batch, -1, height, width))
            if self.offsets is not None:
                residual = residual * valid.reshape(batch, 1, height, width)
        return residual.to(scene.dtype)

    def reference_attention(self, query, tokens, camera):
        batch, cells, channels = query.shape
        height, width = DETAIL_IMAGE_TOKENS
        samples = len(self.pattern)
        points, visible = ground_references(self.reference_points, camera)
        shifts = self.offsets(query).float().reshape(batch, cells, self.views, samples, 2).transpose(1, 2)
        pixel = points.new_tensor((2 / width, 2 / height))
        grid = points[..., None, :] + (self.pattern + 4. * shifts.tanh()) * pixel
        valid = visible[..., None] & (grid.abs() <= 1).all(-1)
        safe_grid = torch.where(valid[..., None], grid, 2.)
        image = tokens.flatten(0, 1).transpose(1, 2).reshape(-1, channels, height, width)
        keys = F.grid_sample(image.float(), safe_grid.flatten(0, 1), align_corners=False)
        keys = keys.reshape(batch, self.views, channels, cells, samples)
        keys = keys.permute(0, 3, 1, 4, 2).flatten(2, 3)
        valid = valid.transpose(1, 2).flatten(2)
        q_weight, k_weight, v_weight = self.attention.in_proj_weight.chunk(3)
        q_bias, k_bias, v_bias = self.attention.in_proj_bias.chunk(3)
        depth = channels // HEADS
        q = F.linear(query, q_weight, q_bias).reshape(batch, cells, HEADS, depth)
        k = F.linear(keys, k_weight, k_bias).reshape(batch, cells, -1, HEADS, depth)
        v = F.linear(keys, v_weight, v_bias).reshape_as(k)
        logits = (q.unsqueeze(2) * k).sum(-1).float() / math.sqrt(depth)
        logits = logits.masked_fill(~valid[..., None], torch.finfo(logits.dtype).min)
        weights = logits.softmax(dim=2).to(v.dtype) * valid[..., None]
        merged = (weights[..., None] * v).sum(dim=2).flatten(-2)
        return self.attention.out_proj(merged), valid.any(-1)
