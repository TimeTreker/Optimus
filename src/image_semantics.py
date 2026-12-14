"""Full-image scene segmentation from DINOv3 context and RGB detail."""

import torch
from torch import nn
from torch.nn import functional as F

from bev_policy import conv
from dinov3_camera import DINOv3CameraEncoder
from rare_image_semantics import RarePixelRefiner, blend_rare_logits, refine_pixels, restrict_signals


CLASS_NAMES = ('其他', '车行道', '人行道', '建筑', '墙与护栏', '杆', '交通灯', '交通标志',
               '植被', '地形', '天空', '行人', '骑行者与两轮车', '机动车', '道路标线', '水面', '其他地面')
RAW_IDS = ((0, 20, 21, 22, 26, 27), (1,), (2,), (3,), (4, 5, 28), (6,), (7,), (8,),
           (9,), (10, 29), (11,), (12,), (13, 18, 19), (14, 15, 16, 17), (24,), (23,), (25,))
COLORS = ((92, 98, 108), (98, 71, 160), (207, 121, 182), (105, 112, 126),
          (156, 133, 120), (179, 177, 175), (253, 174, 50), (241, 224, 67),
          (79, 142, 70), (153, 170, 91), (91, 164, 220), (229, 58, 83),
          (255, 139, 35), (39, 69, 187), (247, 244, 235), (39, 135, 161), (165, 155, 131))
RAW_TO_CLASS = tuple(next(index for index, labels in enumerate(RAW_IDS) if raw in labels) for raw in range(30))


def upsample(value, reference):
    return F.interpolate(value, size=reference.shape[-2:], mode='bilinear', align_corners=False)


class ImageSemanticDecoder(nn.Module):
    def __init__(self, semantic_channels):
        super().__init__()
        self.detail = nn.Sequential(conv(3, 16, 2), conv(16, 24))
        self.mid = nn.Sequential(conv(24, 32, 2), conv(32, 40))
        self.context = nn.Sequential(conv(40, 48, 2), conv(48, 48))
        self.semantic = nn.Sequential(nn.Conv2d(semantic_channels, 64, 1), nn.GroupNorm(8, 64), nn.SiLU())
        self.merge_context = nn.Sequential(conv(124, 64), conv(64, 48))
        self.merge_mid = nn.Sequential(conv(88, 48), conv(48, 32))
        self.merge_detail = nn.Sequential(conv(56, 28), conv(28, 24))
        self.scene = nn.Conv2d(24, len(CLASS_NAMES), 1)
        self.crosswalk = nn.Conv2d(24, 1, 1)
        nn.init.constant_(self.crosswalk.bias, -2.)

    def forward(self, rgb, texture, semantics):
        detail = self.detail(rgb)
        mid = self.mid(detail)
        context = self.context(mid)
        texture = texture.to(dtype=context.dtype)
        semantics = semantics.to(dtype=context.dtype)
        scene = self.merge_context(torch.cat((context, upsample(texture, context),
                                              upsample(self.semantic(semantics), context)), dim=1))
        scene = self.merge_mid(torch.cat((mid, upsample(scene, mid)), dim=1))
        scene = self.merge_detail(torch.cat((detail, upsample(scene, detail)), dim=1))
        return upsample(self.scene(scene), rgb), upsample(self.crosswalk(scene), rgb)[:, 0]


class ImageSegmentationHead(nn.Module):
    def __init__(self, encoder_config):
        super().__init__()
        self.encoder = DINOv3CameraEncoder(encoder_config).eval().requires_grad_(False)
        self.decoder = ImageSemanticDecoder(self.encoder.backbone.num_features)
        self.rare_pixels = None
        self.signal_refiner = None
        self.rare_thresholds = ()
        self.signal_support_mode = 'raw'

    @classmethod
    def from_checkpoint(cls, source):
        model = cls(source['encoder'])
        model.load_state_dict(source['model'])
        # Legacy checkpoints may reproduce the historical two-class override.
        # A decoder-only checkpoint uses the trained 17-way scores for every class.
        mode = source.get('semantic_readout', 'legacy' if 'rare_refinement' in source else 'decoder')
        if mode not in ('legacy', 'decoder'):
            raise ValueError('Unknown semantic readout')
        if mode == 'legacy':
            refinement=source['rare_refinement']
            model.rare_pixels=RarePixelRefiner()
            model.rare_pixels.load_state_dict(refinement['weights'])
            if 'signal_weights' in refinement:
                model.signal_refiner=RarePixelRefiner()
                model.signal_refiner.load_state_dict(refinement['signal_weights'])
            model.rare_thresholds=tuple(refinement['thresholds'])
            model.signal_support_mode=refinement.get('signal_support_mode','raw')
        return model

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def encode(self, rgb):
        image = F.interpolate(rgb, size=self.encoder.image_size[::-1], mode='bilinear',
                              align_corners=False, antialias=True)
        return self.encoder(image, return_semantics=True)

    def decode_features(self, rgb, texture, semantics):
        scene, crosswalk = self.decoder(rgb, texture, semantics)
        if self.rare_pixels is not None:
            scores=restrict_signals(refine_pixels(self.rare_pixels,rgb,self.signal_refiner),rgb,self.signal_support_mode)
            scene=blend_rare_logits(scene,scores,self.rare_thresholds)
        return scene,crosswalk

    def forward(self, rgb):
        return self.decode_features(rgb, *self.encode(rgb))

