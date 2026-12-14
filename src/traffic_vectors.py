"""Native-camera BEV features and a dense head for traffic element vectors."""

from bisect import bisect_right
import numpy as np
from PIL import Image
from shapely.geometry import Polygon
import torch
from torch import nn
from torch.nn import functional as F

from bev_policy import CAMERAS, X_RANGE, Y_RANGE, camera_projection, conv, plane, relative_pose
from semantic_vectors import STYLES, test_point_orders


SHAPES = {
    'stop_line': 2, 'crosswalk': 8, 'direction_arrow': 4, 'yield_marking': 4,
    'stop_marking': 4, 'speed_marking': 4, 'parking_space': 4, 'traffic_light': 1,
    'traffic_sign': 1,
}
SIZE = (64, 56)
HEIGHTS = (0., 2.4, 4.5)
ORIGIN = np.array([X_RANGE[0], Y_RANGE[0]])
CELL = np.array([X_RANGE[1] - X_RANGE[0], Y_RANGE[1] - Y_RANGE[0]]) / SIZE
MAX_OFFSET_M = 8.
MAX_OBJECTS = 64
MARKING_SEMANTICS = ('crosswalk', 'direction_arrow')


def geometry(kind):
    return {1: 'Point', 2: 'LineString'}.get(SHAPES[kind], 'Polygon')


def peak_candidates(scores):
    peaks = scores == F.max_pool2d(scores[:, None], 3, stride=1, padding=1)[:, 0]
    top_scores, cells = scores.masked_fill(~peaks, 0).flatten(1).topk(MAX_OBJECTS, dim=1)
    return peaks, top_scores, cells


def read_camera_batch(directory, rows, indices):
    def read(path):
        with Image.open(path) as image:
            return np.array(image.convert('RGB'), dtype=np.uint8)
    return torch.from_numpy(np.stack([
        np.stack([read(directory / rows[i]['files'][camera]) for camera in CAMERAS]) for i in indices
    ])).permute(0, 1, 4, 2, 3)


class TrafficProjection(nn.Module):
    def __init__(self, calibration):
        super().__init__()
        grids, masks = zip(*(camera_projection(calibration, SIZE, height) for height in HEIGHTS))
        self.register_buffer('grids', torch.stack(grids), persistent=False)
        self.register_buffer('masks', torch.stack(masks), persistent=False)
        x, y = plane(SIZE)
        self.register_buffer('x', x.contiguous(), persistent=False)
        self.register_buffer('y', y.contiguous(), persistent=False)

    def forward(self, images):
        batch, views = images.shape[:2]
        rgb = images.to(self.grids.device).flatten(0, 1).float() / 255
        luma = rgb[:, :1] * .30 + rgb[:, 1:2] * .59 + rgb[:, 2:3] * .11
        contrast = (luma - F.avg_pool2d(luma, 7, stride=1, padding=3, count_include_pad=False)).clamp_min(0)
        values = torch.cat((rgb, contrast), dim=1)
        features = []
        for grid, visible in zip(self.grids, self.masks):
            sampled = F.grid_sample(values, grid.repeat(batch, 1, 1, 1), align_corners=False)
            sampled = sampled.reshape(batch, views, 4, *SIZE)
            mask = visible[None, :, None]
            colors = (sampled[:, :, :3] * mask).sum(1) / mask.sum(1).clamp_min(1)
            detail = (sampled[:, :, 3:] * mask).amax(1)
            features.append(torch.cat((colors, detail), dim=1))
        return torch.cat(features, dim=1)

    def recorded_features(self, directory, rows, indices, temporal, camera_drift=0., odometry_bias=None):
        def project(group):
            images = read_camera_batch(directory,rows,group)
            if camera_drift:
                from learned_camera_lift import camera_image_drift
                images = camera_image_drift(images,camera_drift)
            return self(images)
        if not temporal:
            return project(indices)
        times = [row['sim_time_s'] for row in rows]
        previous = [max(0, bisect_right(times, times[i] - .32, hi=i) - 1) for i in indices]
        unique = sorted(set(indices).union(previous))
        cache = dict(zip(unique,project(unique)))
        old, now = (torch.stack([cache[i] for i in group]) for group in (previous, indices))
        motion = torch.from_numpy(np.stack([relative_pose(rows[a], rows[b]) for a, b in zip(previous, indices)]))
        motion = motion.to(self.grids.device)
        if odometry_bias is not None:
            motion = motion + motion.new_tensor(odometry_bias)
        dx, dy, yaw = motion[:, :, None, None].unbind(1)
        x = dx + yaw.cos() * self.x - yaw.sin() * self.y
        y = dy + yaw.sin() * self.x + yaw.cos() * self.y
        u = 2 * (y - Y_RANGE[0]) / (Y_RANGE[1] - Y_RANGE[0]) - 1
        v = 2 * (x - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]) - 1
        aligned = F.grid_sample(old, torch.stack((u,v), dim=-1), align_corners=False)
        return torch.cat((now, aligned), dim=1)


class RoadFeaturePyramid(nn.Module):
    def __init__(self, detail_channels):
        super().__init__()
        self.stem = conv(detail_channels + 48 + 2, 32)
        self.half_scale = nn.Sequential(conv(32, 48, 2), conv(48, 48))
        self.quarter_scale = nn.Sequential(conv(48, 64, 2), conv(64, 64))
        self.merge_half = conv(48 + 64, 48)
        self.merge_full = conv(32 + 48, 32)
        self.residual = nn.Conv2d(32, 24, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, detail, bev, position):
        bev = F.interpolate(bev, size=detail.shape[-2:], mode='bilinear', align_corners=False)
        full = self.stem(torch.cat((detail, bev, position.expand(len(detail), -1, -1, -1)), dim=1))
        half = self.half_scale(full)
        quarter = self.quarter_scale(half)
        wide = F.interpolate(quarter, size=half.shape[-2:], mode='bilinear', align_corners=False)
        refined = self.merge_half(torch.cat((half, wide), dim=1))
        up = F.interpolate(refined, size=full.shape[-2:], mode='bilinear', align_corners=False)
        return self.residual(self.merge_full(torch.cat((full, up), dim=1)))


class TrafficVectorHead(nn.Module):
    def __init__(self, temporal=False, shared_bev=False, *, shapes=None, geometries=None, style_kinds=(),
                 scene_context=False, scene_pyramid=False, marking_semantics=False, refinement_kinds=(),
                 geometry_refinement_kinds=()):
        super().__init__()
        self.shapes = SHAPES if shapes is None else shapes
        self.geometries = {kind:geometry(kind) for kind in SHAPES} if geometries is None else geometries
        self.style_kinds = tuple(style_kinds)
        detail_channels = 4 * len(HEIGHTS) * (2 if temporal else 1)
        self.local = conv(detail_channels, 16)
        self.bev_adapter = nn.Conv2d(48, 16, 1) if shared_bev else None
        if self.bev_adapter is not None:
            nn.init.normal_(self.bev_adapter.weight, std=.018)
            nn.init.zeros_(self.bev_adapter.bias)
        self.context = nn.Sequential(conv(16, 24, 2), conv(24, 24),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=4, dilation=4), nn.GroupNorm(4, 24), nn.SiLU())
        self.merge = conv(40, 24)
        if (scene_context or scene_pyramid) and not shared_bev:
            raise ValueError('Scene features require the shared TemporalBEV feature')
        self.scene_context = None
        if scene_context:
            self.scene_context = nn.Sequential(nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(48*4*4, 256),
                                               nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 24*8*7),
                                               nn.Unflatten(1, (24,8,7)))
            nn.init.zeros_(self.scene_context[-2].weight)
            nn.init.zeros_(self.scene_context[-2].bias)
        self.scene_pyramid = RoadFeaturePyramid(detail_channels) if scene_pyramid else None
        self.marking_semantics = self.marking_adapter = None
        if marking_semantics:
            if not all(self.geometries.get(kind) == 'Polygon' for kind in MARKING_SEMANTICS):
                raise ValueError('Marking semantics requires crosswalk and arrow polygons')
            self.marking_semantics = nn.Sequential(conv(24, 16), nn.Conv2d(16, len(MARKING_SEMANTICS), 1))
            self.marking_adapter = nn.Conv2d(len(MARKING_SEMANTICS), 24, 1)
            nn.init.zeros_(self.marking_adapter.weight)
            nn.init.zeros_(self.marking_adapter.bias)
        self.outputs = nn.ModuleDict({kind:nn.Conv2d(24, 1 + 2 * count + (len(STYLES) if kind in self.style_kinds else 0), 1)
                                      for kind, count in self.shapes.items()})
        for output in self.outputs.values():
            nn.init.constant_(output.bias[:1], -3.5)
        self.refiners = nn.ModuleDict({kind:nn.Sequential(conv(24, 24), nn.Conv2d(24, self.outputs[kind].out_channels, 1))
                                       for kind in refinement_kinds})
        for refiner in self.refiners.values():
            nn.init.zeros_(refiner[-1].weight)
            nn.init.zeros_(refiner[-1].bias)
        self.geometry_refiners = nn.ModuleDict({
            kind: nn.Sequential(conv(24, 32), nn.Conv2d(32, 32, 3, padding=2, dilation=2),
                                nn.GroupNorm(4, 32), nn.SiLU(), nn.Conv2d(32, 2 * self.shapes[kind], 1))
            for kind in geometry_refinement_kinds})
        for refiner in self.geometry_refiners.values():
            nn.init.zeros_(refiner[-1].weight)
            nn.init.zeros_(refiner[-1].bias)
        x, y = plane(SIZE)
        self.register_buffer('centers', torch.stack((x, y), dim=-1), persistent=False)
        self.register_buffer('position', torch.stack((x / 28., y / 16.))[None], persistent=False)

    @classmethod
    def from_checkpoint(cls, source, *, add_scene_context=False, add_scene_pyramid=False, add_marking_semantics=False,
                        add_refinement_kinds=()):
        recorded_context = source.get('scene_context', False)
        recorded_pyramid = source.get('scene_pyramid', False)
        recorded_semantics = source.get('marking_semantics', False)
        recorded_refiners = tuple(source.get('refinement_kinds', ()))
        refiner_kinds = tuple(dict.fromkeys((*recorded_refiners, *add_refinement_kinds)))
        head = cls(source.get('temporal', False), source.get('shared_bev', False), shapes=source.get('shapes'),
                   geometries=source.get('geometries'), style_kinds=source.get('style_kinds', ()),
                   scene_context=recorded_context or add_scene_context, scene_pyramid=recorded_pyramid or add_scene_pyramid,
                   marking_semantics=recorded_semantics or add_marking_semantics, refinement_kinds=refiner_kinds)
        expanding = tuple(name for name, add, recorded in (('scene_context.', add_scene_context, recorded_context),
                                                           ('scene_pyramid.', add_scene_pyramid, recorded_pyramid),
                                                           ('marking_semantics.', add_marking_semantics, recorded_semantics),
                                                           ('marking_adapter.', add_marking_semantics, recorded_semantics))
                          if add and not recorded)
        expanding += tuple(f'refiners.{kind}.' for kind in refiner_kinds if kind not in recorded_refiners)
        missing, unexpected = head.load_state_dict(source['state_dict'], strict=not expanding)
        if unexpected or any(not key.startswith(expanding) for key in missing):
            raise ValueError('The checkpoint does not match the traffic vector head')
        return head

    def forward(self, native, bev=None, *, return_markings=False):
        if native.shape[-2:] != SIZE:
            native = F.interpolate(native,size=SIZE,mode='bilinear',align_corners=False)
        local = self.local(native)
        if self.bev_adapter is not None:
            if bev is None:
                raise ValueError('This traffic head requires the shared TemporalBEV feature')
            local = local + F.interpolate(self.bev_adapter(bev), size=SIZE, mode='bilinear', align_corners=False)
        context = F.interpolate(self.context(local), size=SIZE, mode='bilinear', align_corners=False)
        features = self.merge(torch.cat((local, context), dim=1))
        if self.scene_context is not None:
            features = features + F.interpolate(self.scene_context(bev), size=SIZE, mode='bilinear', align_corners=False)
        if self.scene_pyramid is not None:
            features = features + self.scene_pyramid(native, bev, self.position)
        markings, marking_features = None, features
        if self.marking_semantics is not None:
            markings = self.marking_semantics(features)
            marking_features = features + self.marking_adapter(markings.sigmoid())
        vectors = {kind: layer(marking_features if kind in MARKING_SEMANTICS else features)
                   for kind, layer in self.outputs.items()}
        for kind, refiner in self.refiners.items():
            vectors[kind] = vectors[kind] + refiner(marking_features if kind in MARKING_SEMANTICS else features)
        for kind, refiner in self.geometry_refiners.items():
            original = vectors[kind]
            end = 1 + 2 * self.shapes[kind]
            correction = refiner(marking_features if kind in MARKING_SEMANTICS else features)
            vectors[kind] = torch.cat((original[:, :1], original[:, 1:end] + correction, original[:, end:]), dim=1)
        return (vectors, markings) if return_markings else vectors

    def decode(self, outputs, thresholds, *, include_cells=False):
        frames = [[] for _ in range(len(next(iter(outputs.values()))))]
        centers = self.centers.detach().cpu()
        for kind, raw in outputs.items():
            if kind not in thresholds:
                continue
            raw = raw.detach()
            count = self.shapes[kind]
            shape_type = self.geometries[kind]
            scores = raw[:, 0].sigmoid()
            _, top_scores, cells = peak_candidates(scores)
            selected = raw.flatten(2).transpose(1, 2).gather(1, cells[..., None].expand(-1, -1, raw.shape[1])).cpu()
            for batch, (confidence, cell_ids) in enumerate(zip(top_scores.cpu().tolist(), cells.cpu().tolist())):
                for index, (score, cell) in enumerate(zip(confidence, cell_ids)):
                    if score < thresholds[kind]:
                        break
                    row, col = divmod(cell, SIZE[1])
                    values = selected[batch, index]
                    points = (values[1:1 + 2 * count].reshape(-1, 2) * MAX_OFFSET_M + centers[row, col]).tolist()
                    if not np.isfinite(points).all():
                        continue
                    if shape_type == 'LineString' and np.linalg.norm(np.diff(points, axis=0), axis=-1).sum() < .65:
                        continue
                    if shape_type == 'Polygon':
                        shape = Polygon(points)
                        if not shape.is_valid or shape.area < .25:
                            continue
                    record = vector_record(kind, points, score, shape_type=shape_type)
                    if kind in self.style_kinds:
                        record['style'] = STYLES[values[1 + 2 * count:].argmax().item()]
                    if include_cells:
                        record['cell'] = [row, col]
                    frames[batch].append(record)
        return [sorted(frame, key=lambda feature: -feature['score']) for frame in frames]


class RecordedTrafficVectors:
    def __init__(self, config, calibration):
        self.learned_detail = config.get('detail_source') == 'learned_camera_lift'
        if not self.learned_detail and config['calibration'] != calibration:
            raise ValueError('Traffic vector checkpoint uses a different camera rig')
        self.projection = None if self.learned_detail else TrafficProjection(calibration)
        self.heads = []
        for source in sorted(config['heads'], key=lambda item: not item.get('temporal', False)):
            temporal = source.get('temporal', False)
            if self.learned_detail and not temporal:
                raise ValueError('Learned traffic detail requires a temporal head')
            head = TrafficVectorHead.from_checkpoint(source)
            self.heads.append((head.eval(), source['thresholds'], temporal))
        self.thresholds = config['thresholds']

    @torch.inference_mode()
    def predict(self, directory, rows, indices, bev=None, *, detail=None, camera_drift=0., odometry_bias=None):
        result = [[] for _ in indices]
        cached = {}
        if self.learned_detail:
            if detail is None:
                raise ValueError('The traffic checkpoint requires the learned camera detail feature')
            cached[True] = detail
        for head, thresholds, temporal in self.heads:
            if temporal not in cached:
                shared = cached.get(True) if not temporal else None
                cached[temporal] = (shared[:, :4 * len(HEIGHTS)] if shared is not None else
                    self.projection.recorded_features(directory, rows, indices, temporal,
                                                      camera_drift, odometry_bias).half().float())
            for combined, elements in zip(result, head.decode(head(cached[temporal], bev), thresholds)):
                combined.extend(elements)
        return result

    def merge(self, core, traffic):
        return [feature for feature in core if feature['kind'] not in self.thresholds] + traffic


def vector_record(kind, points, score=None, *, shape_type=None):
    shape_type = geometry(kind) if shape_type is None else shape_type
    if shape_type == 'Polygon':
        points = [*points, points[0]]
    record = {'kind':kind, 'geometry':shape_type, 'points':points}
    if score is not None:
        record['score'] = score
    return record


def targets_for(features, centers, *, shapes=SHAPES):
    heatmap = np.zeros((len(shapes), *SIZE), dtype=np.float32)
    offsets = np.zeros((len(shapes), MAX_OBJECTS, max(shapes.values()), 2), dtype=np.float16)
    cells = np.full((len(shapes), MAX_OBJECTS), -1, dtype=np.int16)
    counts = np.zeros(len(shapes), dtype=int)
    classes = tuple(shapes)
    for kind, points in features:
        category = classes.index(kind)
        xy = points.mean(0)
        row, col = np.clip(np.floor((xy - ORIGIN) / CELL).astype(int), (0, 0), np.array(SIZE) - 1)
        item = counts[category]
        if heatmap[category, row, col] == 1 or item == MAX_OBJECTS:
            continue
        distance = ((centers - centers[row, col]) / CELL) ** 2
        gaussian = np.exp(-distance.sum(-1) / 2.)
        np.maximum(heatmap[category], gaussian, out=heatmap[category])
        offsets[category, item, :len(points)] = (points - centers[row, col]) / MAX_OFFSET_M
        cells[category, item] = row * SIZE[1] + col
        counts[category] += 1
    return heatmap.astype(np.float16), cells, offsets


def traffic_loss(outputs, heatmap, cells, targets, included, *, geometry_aware=False, known=None,
                 balance_confidence=False, shapes=SHAPES, geometries=None, strict_centers=False, geometry_weight=4.,
                 rank_centers=False, neighboring_anchors=(), class_weights=None, fine_geometry=(),
                 geometry_ranked_anchors=(), polygon_edges=()):
    losses = []
    weights = []
    for index, (kind, raw) in enumerate(outputs.items()):
        if kind not in included:
            continue
        logits = raw[:, 0]
        expected = heatmap[:, index].float()
        positive = expected == 1
        prob = logits.sigmoid()
        if kind in geometry_ranked_anchors:
            positive_weight = 1. + 2. * (1. - prob.detach())
        else:
            positive_weight = 1. if strict_centers else (1 - prob).square()
        pos = (F.softplus(-logits) * positive_weight * positive).sum()
        negative_weight = (~positive).float() if strict_centers else (1 - expected).pow(4)
        neighborhood = None
        if kind in neighboring_anchors or kind in geometry_ranked_anchors:
            # Neighboring anchors can decode the same physical vector when its center falls near a cell boundary.
            coverage = F.avg_pool2d(positive[:, None].float(), 3, stride=1, padding=1, divisor_override=1)[:, 0]
            neighborhood = (coverage == 1) & ~positive
            negative_weight = negative_weight * (coverage == 0)
        if known is not None:
            negative_weight = negative_weight * known[:, index]
        negative_loss = F.softplus(logits) * (1. if strict_centers else prob.square()) * negative_weight
        denominator = positive.sum().clamp_min(1 if balance_confidence else len(logits))
        if balance_confidence:
            hardest = negative_loss.flatten(1).topk(MAX_OBJECTS, dim=1).values
            value = pos / denominator + hardest.mean()
        else:
            value = (pos + negative_loss.sum()) / denominator
        labelled = cells[:, index] >= 0
        if labelled.any():
            count = shapes[kind]
            batch, _ = torch.where(labelled)
            indices = cells[:, index][labelled].long()
            candidate = raw[:, 1:1 + 2 * count].flatten(2)[batch, :, indices].reshape(-1, count, 2)
            target = targets[:, index][labelled][:, :count].float()
            closed = count > 2 if geometries is None else geometries[kind] == 'Polygon'
            alternatives = torch.stack(test_point_orders(target, closed))
            error = F.smooth_l1_loss(candidate.expand_as(alternatives), alternatives, beta=.08, reduction='none')
            value = value + geometry_weight * error.mean((-1, -2)).amin(0).mean()
            if kind in fine_geometry:
                # The evaluation matches ordered vertices by mean distance in metres.
                point_error = (candidate - alternatives).norm(dim=-1).mean(-1).amin(0)
                value = value + .6 * point_error.mean() * MAX_OFFSET_M
            if kind in polygon_edges:
                best = error.mean((-1, -2)).argmin(0)
                aligned = alternatives[best, torch.arange(len(best), device=best.device)]
                predicted_edges = candidate.roll(-1, dims=1) - candidate
                target_edges = aligned.roll(-1, dims=1) - aligned
                value = value + .45 * (predicted_edges - target_edges).norm(dim=-1).mean() * MAX_OFFSET_M
            if neighborhood is not None:
                value = value + neighboring_anchor_loss(raw, batch, indices, target, neighborhood, closed, geometry_weight,
                                                         rank_by_geometry=kind in geometry_ranked_anchors)
            if rank_centers:
                scores = logits.flatten(1)
                invalid = negative_weight.flatten(1) == 0 if neighborhood is not None else positive.flatten(1)
                if known is not None:
                    invalid = invalid | ~known[:, index].flatten(1).bool()
                negatives = scores.masked_fill(invalid, -torch.inf).topk(8, dim=1).values
                value = value + .6 * F.softplus(1.25 + negatives[batch] - scores[batch, indices, None]).mean()
            if geometry_aware:
                metric_error = (candidate.detach() - alternatives).norm(dim=-1).mean(-1).amin(0) * MAX_OFFSET_M
                quality = (.2 + .8 * torch.exp(-metric_error.square() / 1.5**2)).to(logits.dtype)
                present_logits = logits.flatten(1)[batch, indices]
                quality_error = F.binary_cross_entropy_with_logits(present_logits, quality, reduction='none')
                quality_error *= (present_logits.sigmoid() - quality).square()
                value = value + .65 * (quality_error.sum() - pos) / denominator
        weight = 1. if class_weights is None else class_weights.get(kind, 1.)
        losses.append(value * weight)
        weights.append(weight)
    stacked = torch.stack(losses)
    return stacked.mean() if class_weights is None else stacked.sum() / sum(weights)


def neighboring_anchor_loss(raw, batch, cells, points, neighborhood, closed, geometry_weight, *, rank_by_geometry=False):
    row, col = torch.div(cells, SIZE[1], rounding_mode='floor'), cells % SIZE[1]
    delta = torch.tensor(((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)), device=raw.device)
    rows, cols = row[:, None] + delta[:, 0], col[:, None] + delta[:, 1]
    address = rows.clamp(0, SIZE[0]-1)*SIZE[1] + cols.clamp(0, SIZE[1]-1)
    valid = (rows >= 0) & (rows < SIZE[0]) & (cols >= 0) & (cols < SIZE[1])
    valid = valid & neighborhood.flatten(1)[batch[:, None], address]
    label, neighbor = torch.where(valid)
    if not label.numel():
        return raw.new_zeros(())
    cell = address[label, neighbor]
    count = points.shape[1]
    output = raw.flatten(2)[batch[label], :1+2*count, cell]
    # Offsets are measured from a different grid origin even though the physical endpoints stay fixed.
    shift = delta[neighbor] * points.new_tensor(CELL / MAX_OFFSET_M)
    target = points[label] - shift[:, None]
    alternatives = torch.stack(test_point_orders(target, closed))
    prediction = output[:, 1:].reshape(-1,count,2)
    error = F.smooth_l1_loss(prediction.expand_as(alternatives), alternatives, beta=.08, reduction='none')
    confidence_target = torch.full_like(output[:, 0], .4)
    if rank_by_geometry:
        distance = (prediction.detach() - alternatives).norm(dim=-1).mean(-1).amin(0) * MAX_OFFSET_M
        confidence_target = .15 + .8 * torch.sigmoid((.5 - distance) / .15)
    confidence = F.binary_cross_entropy_with_logits(output[:, 0], confidence_target)
    return .35 * (confidence + geometry_weight * error.mean((-1,-2)).amin(0).mean())


def polygon_occupancy(vertices, grid):
    """Test BEV cell centers against each polygon, regardless of winding."""
    start, end = vertices[..., None, :], vertices.roll(-1, dims=-2)[..., None, :]
    x, y = grid.unbind(-1)
    x0, y0 = start.unbind(-1)
    x1, y1 = end.unbind(-1)
    dy = y1 - y0
    side = x < x0 + (x1 - x0) * (y - y0) / dy.masked_fill(dy.abs() < 1.e-6, 1.)
    crossings = ((y0 > y) != (y1 > y)) & side
    return crossings.sum(dim=1).remainder(2).bool()


def marking_region_loss(logits, cells, offsets, kinds, shapes, centers):
    """Teach the vector head spatial category evidence on the labeled BEV regions."""
    grid = centers.flatten(0, 1)
    masks = []
    for kind in MARKING_SEMANTICS:
        index = kinds.index(kind)
        frame, label = torch.where(cells[:, index] >= 0)
        location = grid[cells[frame, index, label].long()]
        vertices = location[:, None] + MAX_OFFSET_M * offsets[frame, index, label, :shapes[kind]].float()
        mask = grid.new_zeros((len(cells), len(grid)))
        mask.index_add_(0, frame, polygon_occupancy(vertices, grid).float())
        masks.append(mask.unflatten(-1, SIZE).clamp_max_(1.))
    truth = torch.stack(masks, dim=1)
    logits = logits.float()
    score = logits.sigmoid()
    axes = (0, 2, 3)
    positives = truth.sum(axes)
    foreground = (truth * (1 - score).square() * F.softplus(-logits)).sum(axes) / positives.clamp_min(1.)
    background = ((1 - truth) * score.square() * F.softplus(logits)).sum(axes) / (1 - truth).sum(axes).clamp_min(1.)
    overlap = (2 * (score * truth).sum(axes) + 1.) / (score.sum(axes) + positives + 1.)
    return (foreground + background + .4 * (1 - overlap) * (positives > 0)).mean()
