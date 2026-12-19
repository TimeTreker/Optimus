"""A lane-local residual readout with directed endpoint context and calibrated hit probabilities."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from metis_v2 import WIDTH, normalize

# Local curve, V3 correction, distance to four window sides at both ends, edge context,
# two V3 scores, tangent + length and incoming/outgoing directions.
CHANNELS = WIDTH+24+24+8+20+2+3+4


def axes(lines):
    u = normalize(lines[:, -1]-lines[:, 0])
    return np.stack([u, np.stack([-u[:, 1], u[:, 0]], 1)], -1)


def junctions(center, pairs, basis):
    """The nearest incident relation and aggregate support, separately for start and end."""
    n = len(center)
    out = np.zeros((n, 2, 10), 'f4')
    if not len(pairs):
        return out.reshape(n, 20)
    i, j, edge = pairs.T
    gap = center[j, 0]-center[i, -1]
    d = np.linalg.norm(gap, axis=1)
    u = normalize(center[i, -1]-center[i, -2])
    v = normalize(center[j, 1]-center[j, 0])
    angle = (u*v).sum(-1)
    order = np.argsort(d+6*(1-edge), kind='stable')
    for k, (a, b, sign) in enumerate(((j, i, -1.), (i, j, 1.))):
        rows, pos = np.unique(a[order], return_index=True)
        ix = order[pos]
        local = np.einsum('ni,nij->nj', sign*gap[ix], basis[rows])
        neighbor = np.einsum('ni,nij->nj', basis[b[ix], :, 0], basis[rows])
        out[rows, k, :8] = np.column_stack([local.clip(-4, 4), neighbor, angle[ix], edge[ix],
                                            d[ix].clip(0., 5.)/5., np.ones(len(rows))])
        out[:, k, 8] = np.bincount(a, minlength=n).clip(0, 8)/8.
        out[:, k, 9] = np.bincount(a, weights=edge, minlength=n).clip(0, 6)/6.
    return out.reshape(n, 20)


def features(x, q, pairs, estimate):
    assert pairs.shape[1] == 3
    center, obj, _ = estimate
    n = len(center)
    basis = axes(center)
    t = np.linspace(0., 1., 12, dtype='f4')[None, :, None]
    straight = (1.-t)*center[:, :1]+t*center[:, -1:]
    local = ((center-straight)@basis).clip(-5., 5.)
    delta = (center-q)@basis
    end = center[:, [0, -1]]
    margins = np.concatenate([end-[-8., -16.], [28., 16.]-end], 2).clip(-2., 3.)
    direction = basis[:, :, 0]
    size = np.linalg.norm(center[:, -1]-center[:, 0], axis=1, keepdims=True)
    tangent = normalize(center[:, [1, -1]]-center[:, [0, -2]])@basis
    z = np.concatenate([x, local.reshape(n, 24), delta.reshape(n, 24)*3, margins.reshape(n, 8),
                        junctions(center, pairs, basis), obj, direction, size/36, tangent.reshape(n, 4)], 1)
    assert z.shape == (n, CHANNELS) and np.isfinite(z).all()
    return z.astype('f4'), basis


class LaneRefiner(nn.Module):
    """Residual along/across the lane. Logits estimate V3 and refined accuracy separately."""
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(CHANNELS, 128), nn.LayerNorm(128), nn.SiLU(),
                                    nn.Linear(128, 96), nn.SiLU())
        self.hidden = nn.Sequential(nn.Linear(96, 96), nn.LayerNorm(96), nn.SiLU())
        self.residual = nn.Linear(96, 24)
        self.quality = nn.Linear(96, 5)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.register_buffer('limit', torch.tensor([1.45, .72]))

    def forward(self, x):
        z = self.shared(x)
        z = z+self.hidden(z)
        shift = self.residual(z).view(-1, 12, 2)
        return self.limit*torch.tanh(shift), self.quality(z)


@torch.inference_mode()
def predict(net, z, basis, center):
    shift, quality = net(torch.as_tensor(z, dtype=torch.float32))
    offset = shift.numpy()@basis.transpose(0, 2, 1)
    adjusted = np.clip(center+offset, [-8., -16.], [28., 16.]).astype('f4')
    # Pure history is handled by the crop ablation, never by the learned shift.
    present = z[:, WIDTH-4] > .5
    adjusted[~present] = center[~present]
    return adjusted, quality.sigmoid().numpy()


def loss(net, batch):
    z, goal, valid = batch
    shift, logits = net(z)
    refdist = goal.norm(dim=2).mean(1)
    dist = (goal-shift).norm(dim=2).mean(1)
    live = z[:, WIDTH-4]
    recovery = z[:, WIDTH-1]
    valid = valid.float()
    weight = (1.+recovery)*live
    influence = weight*valid
    position = F.smooth_l1_loss(shift, goal, reduction='none', beta=.28).mean((1, 2))
    endpoints = F.smooth_l1_loss(shift[:, ::11], goal[:, ::11], reduction='none', beta=.35).mean((1, 2))
    terms = position+.20*endpoints+.18*torch.sigmoid((dist-.5)/.07)+.20*torch.sigmoid((dist-1.)/.09)
    geometric = (terms*influence).sum()/influence.sum().clamp_min(1.)
    after = dist.detach()
    target = torch.stack([valid, valid*(refdist <= 1.), valid*(refdist <= .5),
                          valid*(after <= 1.), valid*(after <= .5)], 1)
    quality = F.binary_cross_entropy_with_logits(logits, target, reduction='none').mean(1)
    calibration = (quality*weight).sum()/weight.sum().clamp_min(1.)
    objective = geometric+.55*calibration
    return objective, torch.stack([objective, geometric, calibration]).detach()
