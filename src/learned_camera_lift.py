"""Map image tokens into ego BEV with attention, without a fixed projection."""

import math

import torch
from torch import nn
from torch.nn import functional as F


RAW_IMAGE_SIZE = (480, 270)
IMAGE_TOKENS = (14, 24)
DETAIL_IMAGE_TOKENS = (28, 48)
DIM = 64
HEADS = 4


def high_resolution_features(semantic, texture):
    return torch.cat((F.interpolate(semantic,size=DETAIL_IMAGE_TOKENS,mode='bilinear',align_corners=False),
                      F.adaptive_max_pool2d(texture,DETAIL_IMAGE_TOKENS)),dim=1)


class FineMarkingAttention(nn.Module):
    def __init__(self, views):
        super().__init__()
        width = 32
        self.image = nn.Conv2d(28, width, 1)
        self.view_embedding = nn.Parameter(torch.randn(views,1,width)*.02)
        self.position = nn.Parameter(torch.randn(math.prod(DETAIL_IMAGE_TOKENS),width)*.02)
        self.query = nn.Conv2d(32, width, 1)
        self.query_norm = nn.LayerNorm(width)
        self.image_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, HEADS, batch_first=True)
        self.output = nn.Conv2d(width,48,1)
        with torch.no_grad():
            self.output.weight.mul_(.02)
            self.output.bias.zero_()

    def forward(self, scene, semantic, texture, views):
        n, _, height, width = scene.shape
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=scene.is_cuda):
            fine = self.image(high_resolution_features(semantic,texture)).flatten(2).transpose(1,2)
            fine = self.image_norm(fine.reshape(n,views,-1,fine.shape[-1]) + self.position + self.view_embedding)
            fine = fine.flatten(1,2)
            query = self.query_norm(self.query(scene).flatten(2).transpose(1,2))
            attended, _ = self.attention(query,fine,fine,need_weights=False)
            residual = self.output(attended.transpose(1,2).reshape(n,-1,height,width))
        return residual.to(scene.dtype)


class LearnedCameraLift(nn.Module):
    def __init__(self, views, size, calibration_hint=False, high_res_detail=False):
        super().__init__()
        self.size = size
        self.keep_view_context=False
        self.texture = nn.Sequential(nn.Conv2d(3, 12, 5, stride=2, padding=2),
            nn.GroupNorm(4, 12), nn.SiLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1), nn.GroupNorm(4, 16), nn.SiLU())
        self.image_tokens = nn.Conv2d(28, DIM, 1)
        self.camera_id = nn.Parameter(torch.randn(views, 1, DIM) * .02)
        self.image_position = nn.Parameter(torch.randn(math.prod(IMAGE_TOKENS), DIM) * .02)
        self.bev_position = nn.Parameter(torch.randn(size * size, DIM) * .02)
        self.register_buffer('other_views',torch.tensor([[j for j in range(views) if i!=j]
                                                         for i in range(views)]),persistent=False)
        self.lidar_query = nn.Conv2d(5, DIM, 3, padding=1)
        self.view_norm = nn.LayerNorm(DIM)
        self.query_norm = nn.LayerNorm(DIM)
        self.token_norm = nn.LayerNorm(DIM)
        self.view_attention = nn.MultiheadAttention(DIM, HEADS, batch_first=True)
        self.attention = nn.MultiheadAttention(DIM, HEADS, batch_first=True)
        self.merge = nn.Sequential(nn.Conv2d(DIM, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU())
        self.coarse = nn.Sequential(nn.Conv2d(32, 12, 1), nn.GroupNorm(4, 12), nn.SiLU())
        self.detail = nn.Conv2d(32, 48, 1)
        self.calibration_hint = None
        if calibration_hint:
            from camera_calibration_hint import CameraCalibrationHint
            with torch.random.fork_rng(devices=[]):
                self.calibration_hint = CameraCalibrationHint(DIM, IMAGE_TOKENS, RAW_IMAGE_SIZE)
        self.high_res_detail = None
        if high_res_detail:
            with torch.random.fork_rng(devices=[]):
                self.high_res_detail = FineMarkingAttention(views)

    def image_grid(self, images, image_features):
        return self.pooled_image_grid(image_features,self.texture(images))

    def pooled_image_grid(self, image_features, texture):
        # Pool onto the same image-token grid before adding the positional embeddings.
        semantic = F.adaptive_avg_pool2d(image_features, IMAGE_TOKENS)
        texture = F.adaptive_max_pool2d(texture, IMAGE_TOKENS)
        return self.image_tokens(torch.cat((semantic,texture),dim=1))

    def forward(self, images, image_features, lidar, views, return_detail, camera_calibration=None,
                calibration_target=None, view_features=None):
        texture = self.texture(images)
        tokens = self.pooled_image_grid(image_features,texture).flatten(2).transpose(1,2)
        appearance = tokens.reshape(len(lidar),views,-1,DIM)
        tokens = appearance + self.image_position + self.camera_id
        by_camera = self.view_norm(tokens.flatten(0,1))
        summaries = F.avg_pool2d(by_camera.transpose(1,2).reshape(-1,DIM,*IMAGE_TOKENS),2)
        summaries = summaries.flatten(2).transpose(1,2).reshape(len(lidar),views,-1,DIM)
        if view_features is None:
            neighbors = summaries[:,self.other_views].flatten(0,1).flatten(1,2)
        else:
            # The camera-map experiment keeps the pooled context local to each sensor.
            neighbors = summaries.flatten(0,1)
        interaction, _ = self.view_attention(by_camera,neighbors,neighbors,need_weights=False)
        if view_features is not None:
            local=self.token_norm(tokens + interaction.reshape_as(tokens))
            view_features.append(local)
            if self.keep_view_context:
                neighbors=summaries[:,self.other_views].flatten(0,1).flatten(1,2)
                interaction,_=self.view_attention(by_camera,neighbors,neighbors,need_weights=False)
        tokens = self.token_norm((tokens + interaction.reshape_as(tokens)).flatten(1,2))
        query = self.lidar_query(lidar).flatten(2).transpose(1,2) + self.bev_position
        keys = tokens
        calibration_loss = None
        if self.calibration_hint is not None and camera_calibration is not None:
            hint, calibration_loss = self.calibration_hint(appearance, camera_calibration,
                                                            target=calibration_target)
            keys = tokens + hint.flatten(1, 2)
        attended, _ = self.attention(self.query_norm(query),keys,tokens,need_weights=False)
        scene = (query + attended).transpose(1,2).reshape(len(lidar),DIM,self.size,self.size)
        scene = self.merge(scene)
        detail = None
        if return_detail:
            detail_logits = self.detail(scene)
            if self.high_res_detail is not None:
                detail_logits = detail_logits + self.high_res_detail(scene,image_features,texture,views)
            detail = F.pixel_shuffle(detail_logits,2)
        return self.coarse(scene), detail, calibration_loss


def camera_image_drift(images, strength=1., *, random=False):
    """Shift and roll image content per camera, with the same change for all paired frames."""
    if not strength:
        return images
    paired = images.ndim == 6
    if not paired:
        images = images[:, None]
    batch, frames, views, channels, height, width = images.shape
    if random:
        pattern = torch.rand((batch,views,3),device=images.device) * 2 - 1
    else:
        pattern = images.new_tensor([[1.,-.5,.7],[-.65,.8,-1.],
                                     [.55,-1.,.6],[-.85,.65,-.45]],dtype=torch.float32)[None]
        pattern = pattern.expand(batch,-1,-1)
    dx,dy,roll = (pattern * (strength * pattern.new_tensor([.05,.05,math.radians(3.)]))).unbind(-1)
    c,s = roll.cos(),roll.sin()
    theta = torch.stack((c,-s*height/width,dx,s*width/height,c,dy),dim=-1)
    theta = theta.reshape(batch,1,views,2,3).expand(-1,frames,-1,-1,-1).reshape(-1,2,3)
    flat = images.reshape(-1,channels,height,width)
    grid = F.affine_grid(theta,flat.shape,align_corners=False)
    shifted = F.grid_sample(flat.float(),grid,padding_mode='border',align_corners=False)
    if not images.is_floating_point():
        shifted = shifted.round()
    result = shifted.to(images.dtype).reshape_as(images)
    return result if paired else result[:,0]
