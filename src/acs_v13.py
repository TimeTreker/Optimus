"""METIS V1.3: local motion, spatial route attention and six coupled horizons.

All pose packets are episode-relative at the read deadline. Absolute positions,
label transforms and future packets have no place in the model interface.
"""
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from acs_native import C, mlp
from acs_native_stream import relative
from acs_v12 import ACS12, Options, read_goal, reference


# Scoped to one synchronous forward. No global model changes or mutable forward hooks.
_read_context = ContextVar('acs13_read_context', default=None)


@dataclass(frozen=True)
class ReadPose:
    # Pose at deadline in the same odometry frame as the published memory.
    deadline: int
    published: int
    pose: tuple
    sigma_xy_m: float
    sigma_yaw_rad: float

    def checked(self, step):
        if self.deadline != step.deadline or self.published > step.deadline:
            raise ValueError('pose unavailable at read deadline')
        if len(self.pose) != 3 or not all(math.isfinite(v) for v in
                (*self.pose, self.sigma_xy_m, self.sigma_yaw_rad)):
            raise ValueError('invalid local pose')
        if min(self.sigma_xy_m, self.sigma_yaw_rad) < 0:
            raise ValueError('negative uncertainty')
        moved = copy(step)  # Stream attaches per-frame IMU and difference channels.
        moved.pose = self.pose
        return moved


class SpatialPlan(nn.Module):
    """Two evaluations of the same shared weights, with opposite lateral axes."""
    def __init__(self, width=96, heads=4):
        super().__init__()
        if width % heads:
            raise ValueError('width must be divisible by heads')
        self.heads = heads
        self.motion = mlp(6, 48, width)
        self.route = mlp(6, 48, width)
        self.time = mlp(5, 48, width)
        self.combine = nn.Sequential(nn.Linear(3*width, width), nn.LayerNorm(width), nn.SiLU())
        self.slots = nn.Parameter(torch.randn(6, width)*.02)
        self.kv = nn.Linear(C+10, 2*width)
        self.environment = nn.Linear(7, 2*width, bias=False)
        self.place = nn.Linear(6, 2*width, bias=False)
        self.q = nn.Linear(width, width)
        self.readout = nn.Linear(width, width)
        self.cross_norm = nn.LayerNorm(width)
        self.temporal = nn.MultiheadAttention(width, heads, batch_first=True)
        self.out_norm = nn.LayerNorm(width)
        self.delta = mlp(width, 96, 2)
        self.vehicle = mlp(6, 64, 12)
        for layer in (self.delta[-1], self.vehicle[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer('horizons', torch.arange(1, 7).float()*.5, persistent=False)

    @staticmethod
    def _paired(x, columns):
        orient = x.new_ones(x.shape[-1])
        orient[list(columns)] = -1
        return torch.cat((x, x * orient), dim=0)

    @staticmethod
    def _restore(x):
        a, b = x.float().chunk(2)
        return (a + b * a.new_tensor([1., -1.])) * .5

    def forward(self, value, ages, pos, ego, goal, context, options, *,
                uncertainty=None, route_prior=None):
        # pos is N x 6, in the same representation as the V1.2 writer.
        # context: four surface probabilities, dynamic probability, vx/16, vy/16.
        b, n = value.shape[:2]
        if pos.shape != (n, 6):
            raise ValueError('spatial coordinates and tokens disagree')
        packet = _read_context.get()
        if packet is not None:
            sigma, route_prior, displacement = packet
            uncertainty = ego.new_tensor(sigma) if sigma else None
            if displacement:
                # Both poses refer to the same read time in a common odometry frame.
                # Express the navigation target in the corrected local frame too.
                dx, dy, da = ego.new_tensor(displacement).unbind(-1)
                x, y = goal[:,0]-dx/40, goal[:,1]-dy/40
                xy = torch.stack((x*da.cos()+y*da.sin(),y*da.cos()-x*da.sin()), -1)
                moved = torch.cat((xy, xy.norm(dim=-1, keepdim=True)), -1).clamp(-2, 2)
                goal = torch.cat((torch.where(goal[:,2:3]>=2,goal[:,:3],moved),goal[:,3:]), -1)
        car = ego.float().clone()
        if not options.difference:
            car[:, 2:4] = 0
        if not options.imu:
            car[:, 4:] = 0
        prior = reference(car, turn=True)
        motion = self._paired(car, (1, 5))
        anchor = self._paired(prior, (1,))
        g = self._paired(goal.float(), (1,))
        g[b:, 3:5] = g[b:, [4, 3]]
        t = self.horizons[None].expand(2*b, -1)
        phase = torch.cat((anchor/20, (t/3)[..., None],
                           (t*motion[:, 1:2]).sin()[..., None],
                           (t*motion[:, 1:2]).cos()[..., None]), -1)
        q = self.combine(torch.cat((self.time(phase), self.motion(motion)[:, None].expand(-1, 6, -1),
                                   self.route(g)[:, None].expand(-1, 6, -1)), -1)) + self.slots

        # Every cell remains reachable. A soft spatial prior follows the constant
        # turn arc and a separate weak bias follows the current local route ray.
        p = self._paired(pos.float()[None], (1, 3)).repeat_interleave(b, dim=0)
        xy = p[..., :2] * 40
        off = xy[:, None] - anchor[:, :, None]
        support = ages[..., 5:].float().clamp(0, 1)
        valid = support.amax(-1) > 0
        # Missing age is 1 in the writer. Pooled inputs include missing cells.
        fresh = (1 - ages[..., :5].float()).clamp(0, 1).minimum(support).amax(-1)
        if uncertainty is None:
            # No measured covariance on these recordings. Source age is used below.
            uncertainty = car.new_zeros((b, 2))
        if uncertainty.shape != (b, 2):
            raise ValueError('expected translational and angular uncertainty')
        sigma = uncertainty.float().clamp_min(0).repeat(2, 1)
        spread = sigma[:, :1] + anchor.norm(dim=-1)*sigma[:, 1:]
        radius = 2.4 + 1.2*t + spread.clamp_max(15)
        bias = -.5 * off.square().sum(-1) / radius[..., None].square()
        ray = F.normalize(g[:, :2], dim=1, eps=1.e-5)
        cross = xy[..., 0]*ray[:, 1:] - xy[..., 1]*ray[:, :1]
        directed = (g[:, 0] > 0) & (g[:, 2] < 2)
        bias = bias.clamp_min(-14.) - .6*(cross[:, None]/radius[..., None]).square().clamp_max(4)*directed[:, None, None]
        if route_prior is not None:
            # Optional external, ego-aligned SD corridor score per token. No write path.
            if route_prior.shape != (b, n):
                raise ValueError('route prior must match local cells')
            bias = bias + route_prior.float().clamp(0, 1).repeat(2, 1)[:, None]/(1+spread[..., None])
        reliability = fresh.repeat(2, 1)[:, None]
        bias = bias + (.05 + reliability).log() - (1-reliability)*spread[..., None].clamp_max(5)
        bias = bias.masked_fill(~valid.repeat(2, 1)[:, None], -torch.inf)

        kv = self.kv(torch.cat((value, ages), -1)).repeat(2, 1, 1) + self.place(p)
        if options.environment:
            kv = kv + self.environment(self._paired(context, (6,)))
        # Explicit null token prevents an all-masked softmax and carries no evidence.
        kv = F.pad(kv, (0, 0, 0, 1))
        bias = F.pad(bias, (0, 1), value=-2.)
        def split_heads(x):
            return x.reshape(2*b, x.shape[1], self.heads, -1).transpose(1, 2)
        k, v = kv.chunk(2, dim=-1)
        attended = F.scaled_dot_product_attention(
            split_heads(self.q(q)), split_heads(k), split_heads(v), attn_mask=bias[:, None])
        h = self.cross_norm(q + self.readout(attended.transpose(1, 2).flatten(2)))
        # Each token is a prediction made now, with no future sensor features.
        joint = self.temporal(h, h, h, need_weights=False)[0]
        res = self._restore(self.delta(self.out_norm(h + joint)))
        vehicle = self._restore(self.vehicle(motion).reshape(-1, 6, 2))
        return prior + res, prior + vehicle


class ACS13(ACS12):
    """Drop-in sensor model. The read pose can be refined without modifying past writes."""
    def __init__(self, options=Options()):
        super().__init__(options)
        self.planner = SpatialPlan()

    def load_trunk(self, state_dict):
        keys = {k:v for k,v in state_dict.items() if not k.startswith('planner.')}
        missing, extra = self.load_state_dict(keys, strict=False)
        if extra or any(not k.startswith('planner.') for k in missing):
            raise ValueError('incompatible V1.2 sensor trunk')

    def forward(self, raw, state=None, *, auxiliary=False, poses=None, route_prior=None):
        # The stored write poses remain in their original odometry frame. The
        # inherited snapshot warp reads the very same state from the refined pose.
        sigma, displacement = None, None
        if poses is not None:
            steps, cams, scans, depth = raw
            if len(poses) != len(steps):
                raise ValueError('expected one local pose per readout')
            updated = [p.checked(f) for p, f in zip(poses, steps)]
            sigma = [(p.sigma_xy_m,p.sigma_yaw_rad) for p in poses]
            displacement = [relative(f.pose, p.pose) for f, p in zip(steps, poses)]
            raw = (updated, cams, scans, depth)
        token = _read_context.set((sigma, route_prior, displacement))
        try:
            return super().forward(raw, state, auxiliary=auxiliary)
        finally:
            _read_context.reset(token)

