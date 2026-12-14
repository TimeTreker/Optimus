"""TemporalBEV scene inference. No route, vehicle controls or planner are needed."""

import torch
from torch import nn
from torch.nn import functional as F

from bev_policy import conv
from freespace_head import FreespaceHead
from image_semantics import ImageSegmentationHead
from lane_graph import DirectedLaneHead
from traffic_vectors import TrafficVectorHead
from train_joint_bev import load_model


class TrafficElementsHead(nn.Module):
    """One shared local map decoder with continuous and discrete readouts."""

    def __init__(self, vector, graph, raster):
        super().__init__()
        self.fusion = nn.Sequential(conv(48 + 24, 32), conv(32, 32), nn.Conv2d(32, 48, 1))
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)
        self.vector = vector
        self.graph = graph
        self.raster = raster
        self.readout_gain = 1.

    def forward(self, shared, detail):
        joint = torch.cat((shared, F.avg_pool2d(detail, 2)), 1)
        residual = self.fusion(joint)
        features = shared + self.readout_gain*residual
        vectors, markings = self.vector(detail, features, return_markings=True)
        return {'vectors': vectors, 'markings': markings, 'lanes': self.graph(features, detail),
                'topology': self.raster(shared+residual)}


class SceneModel(nn.Module):
    def restore_scene(self, checkpoint):
        self.load_state_dict(checkpoint['model'])
        self.traffic.readout_gain = checkpoint.get('readout_gain',1.)
        return checkpoint['thresholds']

    def __init__(self, policy, space, segmentation=None):
        super().__init__()
        self.encoder = load_model(policy).requires_grad_(False)
        self.encoder.history_match.requires_grad_(True)
        self.prior = policy.get('use_odometry_prior', False)
        self.traffic = TrafficElementsHead(TrafficVectorHead.from_checkpoint(policy['traffic_vectors']['heads'][0]),
                                           DirectedLaneHead.from_checkpoint(policy['directed_lane_graph']),
                                           self.encoder.topology_head.requires_grad_(True))
        # Keep only the spatial and temporal sensor encoders in the deployable model.
        for key in ('temporal', 'condition', 'speed_head', 'head', 'vector_head', 'topology_head'):
            delattr(self.encoder, key)
        self.segment = ImageSegmentationHead.from_checkpoint(segmentation).requires_grad_(False) if segmentation else None
        self.space = FreespaceHead.from_checkpoint(space)
        self.fine = nn.Sequential(nn.Conv2d(4, 12, 1), nn.SiLU(), conv(12, 12))
        self.space_residual = nn.Sequential(conv(12 + 24, 16), nn.Conv2d(16, 4, 1))
        nn.init.zeros_(self.space_residual[-1].weight)
        nn.init.zeros_(self.space_residual[-1].bias)
        self.occupancy = nn.Sequential(conv(12 + 24, 16), nn.Conv2d(16, 3, 1))
        self.forecast = nn.Sequential(conv(12 + 24, 16), conv(16, 16), nn.Conv2d(16, 1, 1))
        self.virtual_divider = nn.Sequential(conv(48, 24), conv(24, 16), nn.Conv2d(16, 1, 1))

    def decode(self, shared, detail, returns):
        traffic = self.traffic(shared, detail)
        coarse = F.interpolate(self.space.coarse(shared), size=detail.shape[-2:], mode='bilinear', align_corners=False)
        scene = torch.cat((coarse, detail), dim=1)
        near = self.space.near(scene)
        evidence = torch.cat((self.fine(returns), near), dim=1)
        return {'traffic': traffic, 'space': self.space.classes(near) + self.space_residual(evidence),
                'surface': self.space.road(near)[:, 0], 'occupancy': self.occupancy(evidence),
                'future_1s': self.forecast(evidence)[:, 0], 'virtual_divider': self.virtual_divider(scene)[:, 0]}

    def forward(self, rgb, lidar, motion, returns, *, calibration=None):
        shared, detail = self.encoder.encode_bev(rgb, lidar, motion, return_detail=True,
                                                use_odometry_prior=self.prior, camera_calibration=calibration)
        outputs = self.decode(shared, detail, returns)
        if self.segment is not None:
            views = rgb[:, -1].flatten(0, 1).float() / 255.
            scene, paint = self.segment(views)
            outputs['segmentation'] = {'semantic': scene.unflatten(0, rgb.shape[:1] + rgb.shape[2:3]),
                                       'crosswalk': paint.unflatten(0, rgb.shape[:1] + rgb.shape[2:3])}
        return outputs
