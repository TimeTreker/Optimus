"""Dense ego-frame road and observed free-space predictions from TemporalBEV."""

import torch
from torch import nn
from torch.nn import functional as F

from bev_policy import BEV_SIZE, conv


SIZE = 2 * BEV_SIZE
CLASSES = ('unknown', 'free', 'occupied', 'outside_road')
UNKNOWN, FREE, OCCUPIED, OUTSIDE_ROAD = range(len(CLASSES))
OCCUPANCY_CLASSES = ('unknown', 'unoccupied', 'occupied')


class FreespaceHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.coarse = nn.Sequential(conv(48, 32), conv(32, 24))
        self.near = nn.Sequential(conv(48, 32), conv(32, 32), conv(32, 24))
        self.classes = nn.Conv2d(24, len(CLASSES), 1)
        self.road = nn.Conv2d(24, 1, 1)

    def forward(self, shared, detail):
        coarse = F.interpolate(self.coarse(shared), size=detail.shape[-2:], mode='bilinear', align_corners=False)
        features = self.near(torch.cat((coarse, detail), dim=1))
        return self.classes(features), self.road(features)[:, 0]

    @classmethod
    def from_checkpoint(cls, checkpoint):
        if checkpoint['classes'] != CLASSES or checkpoint['size'] != SIZE:
            raise ValueError('Unexpected free-space class or grid layout')
        head = cls()
        head.load_state_dict(checkpoint['state_dict'])
        return head


def freespace_loss(logits, road_logits, classes, road, weight):
    surface = (classes == FREE) | (classes == OUTSIDE_ROAD)
    dense = F.cross_entropy(logits.float(), classes, weight=weight)
    # Road geometry is a separate auxiliary target, supported here by a ground return.
    road_error = F.binary_cross_entropy_with_logits(road_logits.float(), road.float(), reduction='none')
    return dense + .25 * (road_error * surface).sum() / surface.sum().clamp_min(1)


def occupancy_probabilities(probabilities):
    unoccupied = probabilities[:,FREE] + probabilities[:,OUTSIDE_ROAD]
    return torch.stack((probabilities[:,UNKNOWN],unoccupied,probabilities[:,OCCUPIED]),dim=1)
