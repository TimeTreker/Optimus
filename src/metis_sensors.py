"""Frozen spatial encoding is shared. The evidence pass cannot see another time or map."""
import torch
from torch.nn import functional as F


def sensor_features(scene, spatial, details, motion, returns):
    """Inputs [B,2,C,H,W] are ordered [previous, current]. No temporal cache in 'direct'."""
    if spatial.shape[1] != 2 or details.shape[1] != 2:
        raise ValueError('expected a pair of spatial feature maps')
    align = scene.encoder.align_bev_history
    # Identical to the scene model's cold-start pair, even in the middle of a stream.
    single, fine = align(spatial[:, [1, 1]], details[:, [1, 1]], torch.zeros_like(motion),
                         use_odometry_prior=scene.prior)
    direct = scene.decode(single, fine, returns)
    space = direct['space'].float().softmax(1)
    road = F.interpolate(direct['traffic']['topology'][:, :1].float().sigmoid(),
                         size=space.shape[-2:], mode='bilinear', align_corners=False)
    surface = torch.cat([space, road], 1)
    shared, detail = align(spatial, details, motion, use_odometry_prior=scene.prior)
    return shared, detail, direct, surface


def graph_logits(scene, shared, detail):
    """Lane-only fast path of TrafficElementsHead. No pixel, planner or control path."""
    head = scene.traffic
    fused = head.fusion(torch.cat([shared, F.avg_pool2d(detail, 2)], 1))
    return head.graph(shared + head.readout_gain * fused, detail)
