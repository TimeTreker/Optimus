"""Local paint evidence from the four cameras and the observed LiDAR road plane."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bev_policy import CAMERAS, conv, plane
from crosswalk_image_head import CrosswalkImageResidual
from crosswalk_quality import CrosswalkQuality
from project_road_camera import ground_plane, mount_matrix
from town15_element_targets import GEOMETRIES, SHAPES, STYLED
from traffic_vectors import SIZE, TrafficVectorHead


GROUND_CLASSES = ('stop_line', 'crosswalk', 'direction_arrow', 'lane_divider')


def estimate_surface(cloud, lidar):
    mount = mount_matrix(lidar)
    points = cloud[:, :3] @ mount[:3, :3].T + mount[:3, 3]
    x, y, z = points.T
    nearby = points[(x > 1.) & (x < 15.) & (abs(y) < 4.) & (abs(z) < 1.5)]
    try:
        fitted = ground_plane(nearby, minimum=24)
        return fitted.astype(np.float32), True
    except ValueError:
        height = np.median(nearby[:, 2]) if len(nearby) else 0.
        return np.asarray((0., 0., height), dtype=np.float32), False


class GroundProjection(nn.Module):
    def __init__(self, rig):
        super().__init__()
        resolution = tuple(size * 2 for size in SIZE)
        x, y = plane(resolution)
        self.register_buffer('ground_xy', torch.stack((x, y, torch.ones_like(x)), dim=-1))
        transforms, focal_lengths = [], []
        for name in CAMERAS:
            camera = rig[name]
            transforms.append(np.linalg.inv(mount_matrix(camera))[:3].astype(np.float32))
            attributes = camera['attributes']
            aspect = int(attributes['image_size_x']) / int(attributes['image_size_y'])
            focal = 1. / math.tan(math.radians(float(attributes['fov'])) / 2.)
            focal_lengths.append((focal, -focal * aspect))
        self.register_buffer('to_camera', torch.from_numpy(np.stack(transforms)))
        self.register_buffer('focal', torch.tensor(focal_lengths))

    def sampling_grid(self, planes):
        batch = len(planes)
        z = torch.einsum('hwk,bk->bhw', self.ground_xy, planes)
        point = torch.cat((self.ground_xy[None, ..., :2].expand(batch, -1, -1, -1), z[..., None]), dim=-1)
        optical = torch.einsum('bhwk,vqk->bvhwq', point, self.to_camera[:, :, :3]) + self.to_camera[None, :, None, None, :, 3]
        depth = optical[..., :1]
        grid = optical[..., 1:] * self.focal[None, :, None, None] / depth.clamp_min(.65)
        visible = (depth > .65) & (grid.abs().amax(dim=-1, keepdim=True) < .995)
        return grid, visible

    def dense_crosswalk(self, probabilities, planes):
        _, views = probabilities.shape[:2]
        # Keep the camera sampling coordinates at the same precision as the RGB projection.
        with torch.autocast(planes.device.type, enabled=False):
            grid, visible = self.sampling_grid(planes.float())
        samples = F.grid_sample(probabilities.flatten(0, 1).float(), grid.flatten(0, 1), align_corners=False)
        samples = samples.unflatten(0, (-1, views))
        weights = (1. - grid[..., :1].abs()).clamp_min(.05) * visible
        weights = weights.permute(0, 1, 4, 2, 3)
        mean = (samples * weights).sum(1) / weights.sum(1).clamp_min(.05)
        strongest = (samples * visible.permute(0, 1, 4, 2, 3)).amax(1)
        return F.pixel_unshuffle(torch.cat((mean, strongest), dim=1), 2)

    def forward(self, rgb, planes):
        batch, views = rgb.shape[:2]
        images = rgb.flatten(0, 1).float() / 255.
        gray = images[:, :1] * .3 + images[:, 1:2] * .59 + images[:, 2:3] * .11
        detail = gray - F.avg_pool2d(gray, 11, stride=1, padding=5, count_include_pad=False)
        images = torch.cat((images, detail.clamp_min(0.), (-detail).clamp_min(0.)), dim=1)
        grid, visible = self.sampling_grid(planes)
        samples = F.grid_sample(images, grid.flatten(0, 1), align_corners=False)
        samples = samples.unflatten(0, (batch, views))
        weights = (1. - grid[..., :1].abs()).clamp_min(.05) * visible
        weights = weights.permute(0, 1, 4, 2, 3)
        color = (samples[:, :, :3] * weights).sum(1) / weights.sum(1).clamp_min(.05)
        paint = (samples[:, :, 3:] * visible.permute(0,1,4,2,3)).amax(1)
        observed = visible.any(dim=1).permute(0, 3, 1, 2).float()
        return F.pixel_unshuffle(torch.cat((color, paint, observed), dim=1), 2)


class GroundedTrafficHead(nn.Module):
    def __init__(self, kinds=GROUND_CLASSES, *, refinement_kinds=(), geometry_refinement_kinds=(), camera_crosswalk=False,
                 crosswalk_quality_scale=0.):
        super().__init__()
        self.kinds = tuple(kinds)
        self.texture = nn.Sequential(conv(24, 32), conv(32, 12))
        self.vectors = TrafficVectorHead(shared_bev=True, shapes={kind:SHAPES[kind] for kind in kinds},
                                         geometries={kind:GEOMETRIES[kind] for kind in kinds},
                                         style_kinds=tuple(kind for kind in kinds if kind in STYLED), marking_semantics=True,
                                         refinement_kinds=refinement_kinds,
                                         geometry_refinement_kinds=geometry_refinement_kinds)
        self.camera_crosswalk = CrosswalkImageResidual() if camera_crosswalk else None
        self.crosswalk_quality = CrosswalkQuality(crosswalk_quality_scale) if crosswalk_quality_scale else None

    def camera_features(self, rgb, surfaces, projection):
        if self.camera_crosswalk is None:
            raise ValueError('This head has no image crosswalk branch')
        logits = self.camera_crosswalk.view(rgb.flatten(0, 1)).unflatten(0, rgb.shape[:2])
        probabilities = logits.float().sigmoid()
        pixels = torch.ones((len(CAMERAS), probabilities.shape[-2]), device=rgb.device, dtype=probabilities.dtype)
        pixels[CAMERAS.index('rear'), round(probabilities.shape[-2] * (218. / 270.)):] = 0
        probabilities = probabilities * pixels[None, :, None, :, None]
        return projection.dense_crosswalk(probabilities, surfaces), probabilities

    def forward(self, ground, shared, *, return_markings=False):
        sensor, guidance = ground[:, :24], ground[:, 24:]
        if self.training:
            gain = 0.8 + .4 * torch.rand((len(ground), 1, 1, 1), device=ground.device)
            appearance, visibility = sensor[:, :20] * gain, sensor[:, 20:]
            sensor = torch.cat((appearance, visibility), dim=1)
            keep_context = torch.rand((len(shared), 1, 1, 1), device=shared.device) > .55
            shared = shared * keep_context
        result = self.vectors(self.texture(sensor), shared * .35, return_markings=return_markings)
        vectors = result[0] if return_markings else result
        if self.camera_crosswalk is not None:
            if guidance.shape[1] != 8:
                raise ValueError('Expected projected camera crosswalk evidence in the grounded head')
            correction = self.camera_crosswalk(torch.cat((sensor, guidance), dim=1), shared * .35)
            vectors['crosswalk'] = vectors['crosswalk'] + correction
        if self.crosswalk_quality is not None:
            vectors['crosswalk'] = self.crosswalk_quality(vectors['crosswalk'], sensor, shared)
        return result

    @classmethod
    def from_checkpoint(cls, record):
        head = cls(record['kinds'], refinement_kinds=record.get('refinement_kinds', ()),
                   geometry_refinement_kinds=record.get('geometry_refinement_kinds', ()),
                   camera_crosswalk=record.get('camera_crosswalk', False),
                   crosswalk_quality_scale=record.get('crosswalk_quality_scale', 0.))
        head.load_state_dict(record['state_dict'])
        return head


class PaintAnchorRanker(nn.Module):
    """Score an arrow center using local camera texture rather than map-wide context."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(conv(24,32), conv(32,32),
            nn.Conv2d(32,32,5,padding=4,dilation=2), nn.GroupNorm(4,32), nn.SiLU(), conv(32,24))
        self.output = nn.Conv2d(24,1,1)
        nn.init.constant_(self.output.bias,-3.)

    def forward(self, ground):
        return self.output(self.features(ground))[:,0]

    def proposals(self, ground, baseline_geometry):
        visible = ground[:,20:].amax(dim=1) > .5
        logits = self(ground).float().masked_fill(~visible,-40.)
        # Retain several genuine alternatives without flooding the vector decoder.
        maxima = logits == F.max_pool2d(logits[:,None],3,stride=1,padding=1)[:,0]
        top = logits.masked_fill(~maxima,-40.).flatten(1).topk(10,dim=1).indices
        retained = torch.zeros_like(maxima.flatten(1)).scatter_(1,top,True).view_as(maxima)
        logits = logits.masked_fill(~retained,-40.)
        return torch.cat((logits[:,None],baseline_geometry[:,1:].float()),dim=1)

    @classmethod
    def from_checkpoint(cls, record):
        model = cls()
        model.load_state_dict(record['state_dict'])
        return model
