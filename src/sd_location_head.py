"""Road-level sensor readout. Forward never takes a pose, route, SD crop or past estimate."""
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from metis_horizon import WideGraph

BASE_SHA = 'e46cdb446841b81c918699adc24eb9094b3c195ea970c635e38937c2f1583ced'
# Forward/right. Output cells [-16,40) x [-24,24) have one metre spacing.
X0, Y0, H, W = -16, -24, 56, 48


def encoder():
    base = Path('/base.pt')
    assert sha256(base.read_bytes()).hexdigest() == BASE_SHA
    state = torch.load(base, map_location='cpu', weights_only=True)['model']
    net = WideGraph()
    net.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('wide.')})
    return net.eval().requires_grad_(False)


@torch.no_grad()
def features(net, raster):
    # The spatial hint wasn't archived. Use the same explicit zero hint in train and replay.
    hint = torch.zeros((len(raster),44,32,8), device=raster.device)
    _, (early, late) = net.encode(raster, hint)
    return torch.cat((early,late),1)[:,:,8:36,4:28].contiguous()


class RoadHead(nn.Module):
    """Eight travel directions, road-group connection heatmap, multiple-lane support."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(56,32,1), nn.GroupNorm(4,32), nn.SiLU(),
            nn.Conv2d(32,32,3,padding=1), nn.GroupNorm(4,32), nn.SiLU(),
            nn.Conv2d(32,32,3,padding=2,dilation=2), nn.GroupNorm(4,32), nn.SiLU(),
            nn.Conv2d(32,40,1), nn.PixelShuffle(2))

    def forward(self, bev):
        return self.layers(bev)


def direction(v):
    angle = np.arctan2(v[:,1],v[:,0])*(4/math.pi)
    k = np.floor(angle).astype(int)
    return k%8, (k+1)%8, angle-k
