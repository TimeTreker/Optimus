"""Encode noisy camera metadata into soft attention keys, without pixel projection."""

import math

import torch
from torch import nn
from torch.nn import functional as F


# Position in metres, yaw/pitch/roll and horizontal FOV in radians, and normalized optical centre.
NOISE_LIMITS = (.20, .20, .20, *([math.radians(3.)] * 3), math.radians(5.), .04, .04)
PARAMETERS = len(NOISE_LIMITS)


def camera_parameters(rig, cameras):
    rows = []
    for name in cameras:
        sensor = rig.get(name)
        if sensor is None:
            rows.append([float('nan')] * PARAMETERS)
            continue
        mount, optics = sensor['mount'], sensor['attributes']
        angles = [math.radians(float(mount.get(f'{axis}_deg', 0.))) for axis in ('yaw', 'pitch', 'roll')]
        centre = [2 * float(optics.get(f'principal_{axis}_px', float(optics[f'image_size_{axis}']) / 2))
                  / float(optics[f'image_size_{axis}']) - 1 for axis in ('x', 'y')]
        rows.append([*mount['xyz_m'], *angles, math.radians(float(optics['fov'])), *centre])
    return torch.tensor(rows, dtype=torch.float32)


def reflect_camera_parameters(values):
    signs = values.new_tensor((1, -1, 1, -1, 1, -1, 1, -1, 1))
    return values[..., [0, 2, 1, 3], :] * signs


def training_camera_parameters(values, generator):
    batch, views, width = values.shape
    draw = torch.rand((batch, views, width + 2), device=values.device, generator=generator)
    noise = (2 * draw[..., :width] - 1) * values.new_tensor(NOISE_LIMITS)
    noisy = values + noise * (draw[..., -2:-1] < .8)
    missing = (draw[..., -1:] < .12) | (draw[:, :1, -2:-1] > .92)
    return noisy.masked_fill(missing, torch.nan)


def biased_camera_parameters(values):
    signs = values.new_tensor(((1., -.7, .8, 1., -.6, .7, .65, .8, -.6),
                               (-.6, .9, -.9, -.8, 1., -.7, -.7, -.6, .9),
                               (.7, .8, .6, .7, .8, -.9, .55, -.7, .6),
                               (-.9, -.7, .6, -.65, -.8, .8, -.65, .7, -.5)))
    return values + signs * values.new_tensor(NOISE_LIMITS)


def calibration_correction_loss(adjusted, provided, nominal):
    valid = (provided.isfinite() & nominal.isfinite()).all(dim=-1, keepdim=True)
    target = torch.where(valid, nominal, adjusted.detach())
    error = (adjusted - target) / adjusted.new_tensor(NOISE_LIMITS)
    loss = F.smooth_l1_loss(error, torch.zeros_like(error), reduction='sum', beta=.20)
    return loss / (valid.sum() * PARAMETERS).clamp_min(1)


class CameraCalibrationHint(nn.Module):
    def __init__(self, dim, grid, image_size):
        super().__init__()
        height, width = grid
        v, u = torch.meshgrid(2 * (torch.arange(height) + .5) / height - 1,
                              2 * (torch.arange(width) + .5) / width - 1, indexing='ij')
        self.register_buffer('uv', torch.stack((u.flatten(), v.flatten()), dim=-1), persistent=False)
        self.aspect = image_size[1] / image_size[0]
        self.correct = nn.Sequential(nn.Linear(dim + 12, 48), nn.SiLU(),
                                     nn.Linear(48, PARAMETERS + 1))
        nn.init.zeros_(self.correct[-1].weight)
        nn.init.zeros_(self.correct[-1].bias)
        self.encode = nn.Sequential(nn.Linear(6, 48), nn.SiLU(), nn.Linear(48, dim))
        with torch.no_grad():
            self.encode[-1].weight.mul_(.05)
            self.encode[-1].bias.zero_()

    def adjusted(self, image_tokens, parameters):
        available = parameters.isfinite().all(dim=-1, keepdim=True)
        safe = torch.where(available, parameters, 0.)
        angles = safe[..., 3:6]
        normalized = torch.cat((safe[..., :3] / 3, angles.sin(), angles.cos(), safe[..., 6:]), dim=-1)
        estimate = self.correct(torch.cat((image_tokens.mean(dim=-2), normalized), dim=-1))
        correction = estimate[..., :PARAMETERS].tanh() * (2 * safe.new_tensor(NOISE_LIMITS))
        return safe + correction, estimate[..., -1:].sigmoid() * available

    def forward(self, image_tokens, parameters, *, target=None):
        camera, weight = self.adjusted(image_tokens, parameters)
        supervision = calibration_correction_loss(camera, parameters, target) if target is not None else None
        yaw, pitch, roll = camera[..., 3:6].unbind(dim=-1)
        cy, sy, cp, sp = yaw.cos(), yaw.sin(), pitch.cos(), pitch.sin()
        front = torch.stack((cy * cp, sy * cp, sp), dim=-1)
        right = torch.stack((-sy, cy, torch.zeros_like(sy)), dim=-1)
        up = torch.linalg.cross(front, right)
        c, s = roll.cos()[..., None], roll.sin()[..., None]
        horizontal, vertical = c * right + s * up, c * up - s * right
        u, v = (self.uv - camera[..., None, 7:9]).unbind(dim=-1)
        spread = (camera[..., 6:7].clamp(.35, 2.7) / 2).tan()
        direction = (front[..., None, :] + (u * spread)[..., None] * horizontal[..., None, :]
                     - (v * spread * self.aspect)[..., None] * vertical[..., None, :])
        origin = (camera[..., None, :3] / 3).expand_as(direction)
        ray = torch.cat((F.normalize(direction, dim=-1), origin), dim=-1)
        return self.encode(ray) * weight[..., None], supervision
