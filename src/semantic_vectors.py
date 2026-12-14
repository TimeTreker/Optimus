"""Continuous, ego-frame semantic map vectors predicted from temporal BEV features."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


KINDS = ('road_boundary', 'lane_marking', 'stop_line', 'crosswalk')
STYLES = ('solid', 'broken', 'solidsolid', 'brokenbroken', 'solidbroken', 'brokensolid')
POINT_COUNTS = (6, 6, 2, 8)
GRID = (12, 12)
SLOTS = 2
OFFSET_M = 8.


def anchor_centers(bounds):
    axes = [np.linspace(low, high, size, endpoint=False) + (high - low) / (2 * size)
            for (low, high), size in zip(bounds, GRID)]
    return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).astype(np.float32)


def test_point_orders(points, closed):
    """Equivalent vertex orders for a line or closed polygon."""
    reverse = points.flip(-2) if isinstance(points, torch.Tensor) else np.flip(points, axis=-2)
    if not closed:
        return (points, reverse)
    if isinstance(points, torch.Tensor):
        return tuple(order.roll(shift, -2) for order in (points, reverse) for shift in range(points.shape[-2]))
    return tuple(np.roll(order, shift, axis=-2) for order in (points, reverse) for shift in range(points.shape[-2]))


class SemanticVectorHead(nn.Module):
    def __init__(self, bounds, extra_channels=0):
        super().__init__()
        self.register_buffer('anchors', torch.from_numpy(anchor_centers(bounds)))
        self.trunk = nn.Sequential(
            nn.Conv2d(98 + 2 * extra_channels, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=2, dilation=2), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
        )
        self.predictors = nn.ModuleList(
            nn.Conv2d(48, SLOTS * (1 + 2 * count + (len(STYLES) if kind == 'lane_marking' else 0)), 1)
            for kind, count in zip(KINDS, POINT_COUNTS)
        )
        with torch.no_grad():
            for layer in self.predictors:
                layer.bias.view(SLOTS, -1)[:, 0].fill_(-2)

    def forward(self, bev):
        avg = F.adaptive_avg_pool2d(bev, GRID)
        peak = F.adaptive_max_pool2d(bev, GRID)
        xy = (self.anchors / 20).permute(2, 0, 1).expand(bev.shape[0], -1, -1, -1)
        shared = self.trunk(torch.cat((avg, peak, xy), dim=1))
        output = []
        for layer, count in zip(self.predictors, POINT_COUNTS):
            raw = layer(shared).reshape(bev.shape[0], SLOTS, -1, *GRID).permute(0, 1, 3, 4, 2)
            offsets = raw[..., 1:1 + 2 * count].reshape(bev.shape[0], SLOTS, *GRID, count, 2)
            output.append((raw[..., 0], offsets, raw[..., 1 + 2 * count:]))
        return tuple(output)


def unpack_predictions(output, anchors, minimum=.05):
    """Turn the trained head's coordinates into semantic LineStrings and Polygons."""
    batch = [[] for _ in range(output[0][0].shape[0])]
    anchors = np.asarray(anchors)
    for kind, (logits, offsets, style_logits) in zip(KINDS, output):
        scores = logits.detach().sigmoid().cpu().numpy()
        points = offsets.detach().cpu().numpy() * OFFSET_M + anchors[..., None, :]
        styles = style_logits.detach().argmax(-1).cpu().numpy() if kind == 'lane_marking' else None
        for b, slot, row, col in np.argwhere(scores >= minimum):
            index = b, slot, row, col
            line = points[index].tolist()
            if kind == 'crosswalk':
                line.append(line[0].copy())
            feature = {'kind': kind, 'geometry': 'Polygon' if kind == 'crosswalk' else 'LineString',
                       'points': line, 'score': float(scores[index])}
            if styles is not None:
                feature['style'] = STYLES[styles[index]]
            batch[b].append(feature)
    return batch


def select_vectors(predictions, thresholds):
    from shapely.geometry import Polygon

    kept = {kind: [] for kind in KINDS}
    shapes = {kind: [] for kind in KINDS}
    for feature in sorted(predictions, key=lambda item: -item['score']):
        kind = feature['kind']
        if feature['score'] < thresholds[kind]:
            continue
        points = np.asarray(feature['points'])
        if not np.isfinite(points).all():
            continue
        others = shapes[kind]
        if kind == 'crosswalk':
            polygon = Polygon(points)
            area = polygon.area
            if not polygon.is_valid or area < 1:
                continue
            xmin, ymin, xmax, ymax = polygon.bounds
            duplicate = False
            for other, (a, b, c, d), other_area in others:
                if xmin >= c or xmax <= a or ymin >= d or ymax <= b:
                    continue
                intersection = polygon.intersection(other).area
                if intersection > .45 * (area + other_area - intersection):
                    duplicate = True
                    break
            if duplicate:
                continue
            others.append((polygon, (xmin, ymin, xmax, ymax), area))
        else:
            if np.linalg.norm(np.diff(points, axis=0), axis=1).sum() < .65:
                continue
            if others:
                prior = np.asarray(others)
                plausible = prior[np.linalg.norm(prior.mean(1) - points.mean(0), axis=1) < 1.]
                if any((np.linalg.norm(plausible - order, axis=-1).mean(-1) < .85).any()
                       for order in (points, points[::-1])):
                    continue
            others.append(points)
        kept[kind].append(feature)
    return [feature for kind in KINDS for feature in kept[kind]]


def vector_loss(output, present, offsets, styles, style_weights=None):
    losses = []
    for index, (logits, points, style_logits) in enumerate(output):
        positive = present[:, index].bool()
        negative = ~positive
        prob = logits.sigmoid()
        bce = F.binary_cross_entropy_with_logits(logits, positive.float(), reduction='none')
        fg = (bce * (1 - prob).square() * positive).sum() / positive.sum().clamp_min(1)
        bg = (bce * prob.square() * negative).sum() / (positive.sum() + logits.shape[0]).clamp_min(1)
        value = fg + .55 * bg
        if positive.any():
            predicted = points[positive]
            expected = offsets[:, index][positive][:, :POINT_COUNTS[index]]
            alternatives = torch.stack(test_point_orders(expected, KINDS[index] == 'crosswalk'))
            errors = F.smooth_l1_loss(predicted.expand_as(alternatives), alternatives, beta=.16, reduction='none')
            geometry = errors.mean((-1,-2))
            if KINDS[index] in {'road_boundary','lane_marking'}:
                curvature = F.smooth_l1_loss(predicted.diff(n=2,dim=-2).expand_as(alternatives[...,2:,:]),
                                             alternatives.diff(n=2,dim=-2),beta=.12,reduction='none')
                geometry = geometry + .32 * curvature.mean((-1,-2))
            value = value + 5 * geometry.amin(0).mean()
            if KINDS[index] == 'lane_marking':
                value = value + .35 * F.cross_entropy(style_logits[positive], styles[positive].long(),weight=style_weights)
        losses.append(value)
    return torch.stack(losses).mean()
