"""A small temporal camera/LiDAR BEV policy. Geometry is vehicle-local."""

import math

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from semantic_vectors import SemanticVectorHead


CAMERAS = ('front', 'left', 'right', 'rear')
IMAGE_SIZE = (96, 54)
BEV_SIZE = 32
X_RANGE = (-8.0, 28.0)
Y_RANGE = (-16.0, 16.0)
SECONDS = (0.5, 1.0, 2.0, 3.0, 4.0)
STATE_SIZE = 13
MANEUVERS = ('follow', 'left', 'right', 'stop')
ACTIONS = ('steer', 'throttle', 'brake')


def camera_size(checkpoint):
    if checkpoint.get('camera_lift'):
        from learned_camera_lift import RAW_IMAGE_SIZE
        return RAW_IMAGE_SIZE
    config = checkpoint.get('image_encoder')
    return tuple(config['image_size']) if config else IMAGE_SIZE


def matches_sensor_rig(calibration, checkpoint):
    expected = checkpoint['calibration']
    if checkpoint.get('camera_lift'):
        return calibration.get('lidar') == expected.get('lidar')
    return calibration == expected


def resize_camera(image, size=IMAGE_SIZE):
    return np.asarray(image.convert('RGB').resize(size, Image.Resampling.BILINEAR)).transpose(2, 0, 1).copy()


def camera_pixels(measurement, size=IMAGE_SIZE):
    bgra = np.frombuffer(measurement.raw_data, dtype=np.uint8).reshape(measurement.height, measurement.width, 4)
    return resize_camera(Image.fromarray(np.ascontiguousarray(bgra[..., 2::-1])), size)


def lidar_grid(points, mount):
    xyz = points[:, :3] + np.asarray(mount['xyz_m'], dtype=np.float32)
    x = np.floor((xyz[:, 0] - X_RANGE[0]) * BEV_SIZE / (X_RANGE[1] - X_RANGE[0])).astype(int)
    y = np.floor((xyz[:, 1] - Y_RANGE[0]) * BEV_SIZE / (Y_RANGE[1] - Y_RANGE[0])).astype(int)
    z = np.digitize(xyz[:, 2], (0.25, 0.85, 1.65))
    keep = (x >= 0) & (x < BEV_SIZE) & (y >= 0) & (y < BEV_SIZE)
    flat = (z[keep] * BEV_SIZE + x[keep]) * BEV_SIZE + y[keep]
    counts = np.bincount(flat, minlength=4 * BEV_SIZE ** 2).reshape(4, BEV_SIZE, BEV_SIZE).astype(np.float32)
    reflect = np.zeros((BEV_SIZE, BEV_SIZE), dtype=np.float32)
    np.maximum.at(reflect, (x[keep], y[keep]), points[keep, 3])
    return np.concatenate((np.log1p(counts) / 3, reflect[None]), axis=0)


def route_state(row, route, vehicle_params):
    """Pack ego state and navigation hints in the checkpoint's conditioning order."""
    vehicle, nav, imu = row['vehicle'], row['navigation'], row['imu']
    ego_features = (vehicle['speed_mps'] / 5, vehicle['steer_left_deg'] / 50, vehicle['steer_right_deg'] / 50,
                    imu['gyro_radps'][2], (vehicle_params.get('wheelbase_m') or 3.66155) / 5,
                    vehicle_params.get('dimensions_m', [5.9, 2.0, 2.7])[1] / 3)
    target = route['anchors'][nav['target_anchor']]
    fix = row['gnss']
    north = target['latitude'] - fix['latitude']
    east = (target['longitude'] - fix['longitude']) * math.cos(math.radians(fix['latitude']))
    bearing = nav.get('sd_bearing_rad', math.atan2(east, north)) - imu.get('compass_rad', 0.0)
    navigation_features = (min(nav['target_distance_m'], 140) / 140, math.sin(bearing), math.cos(bearing),
                           *(float(nav['maneuver'] == command) for command in MANEUVERS))
    return np.asarray(ego_features + navigation_features, dtype=np.float32)


def relative_pose(old, new):
    a, b = old['odom'], new['odom']
    dx, dy = b['x_m'] - a['x_m'], b['y_m'] - a['y_m']
    c, s = math.cos(a['yaw_rad']), math.sin(a['yaw_rad'])
    return np.array([dx * c + dy * s, -dx * s + dy * c, b['yaw_rad'] - a['yaw_rad']], dtype=np.float32)


def plane(size=BEV_SIZE):
    def centers(bounds, count):
        resolution = (bounds[1] - bounds[0]) / count
        return bounds[0] + (torch.arange(count).float() + 0.5) * resolution
    height, width = (size, size) if isinstance(size, int) else size
    return torch.meshgrid(centers(X_RANGE, height), centers(Y_RANGE, width), indexing='ij')


def camera_projection(calibration, size=BEV_SIZE, height_m=.25):
    x, y = plane(size)
    grids, masks = [], []
    for name in CAMERAS:
        mount = calibration[name]['mount']
        yaw, pitch = (math.radians(mount[key]) for key in ('yaw_deg', 'pitch_deg'))
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        forward = torch.tensor([cy * cp, sy * cp, sp])
        right = torch.tensor([-sy, cy, 0])
        up = torch.linalg.cross(forward, right)
        points = torch.stack((x, y, torch.full_like(x, height_m)), dim=-1) - torch.tensor(mount['xyz_m'])
        depth = points @ forward
        optics = calibration[name]['attributes']
        scale = math.tan(math.radians(float(optics['fov'])) / 2)
        aspect = float(optics.get('image_size_x', IMAGE_SIZE[0])) / float(optics.get('image_size_y', IMAGE_SIZE[1]))
        u = (points @ right) / depth.clamp_min(0.01) / scale
        v = -(points @ up) / depth.clamp_min(0.01) / scale * aspect
        grids.append(torch.stack((u, v), dim=-1))
        masks.append((depth > 0.5) & (u.abs() < 1) & (v.abs() < 1))
    return torch.stack(grids), torch.stack(masks).float()


def conv(in_channels, out_channels, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride, 1),
                         nn.GroupNorm(4, out_channels), nn.SiLU())


class MetisBEV(nn.Module):
    def __init__(self, calibration, use_camera=True, structured=False, topology=False, semantic_vectors=False,
                 semantic_ground_detail=False, image_encoder=None, camera_lift=None, temporal_fusion=None,
                 calibration_hint=False, high_res_detail=False, scene_conditioned_speed=False):
        super().__init__()
        self.use_camera = use_camera
        self.structured = structured
        self.scene_conditioned_speed = scene_conditioned_speed
        self.semantic_ground_detail = semantic_ground_detail
        self.image_encoder_config = image_encoder
        self.camera_lift_config = camera_lift
        self.temporal_fusion_config = temporal_fusion
        self.calibration_hint_config = calibration_hint
        self.high_res_detail_config = high_res_detail
        self.camera_lift = None
        self.history_match = None
        if image_encoder and not use_camera:
            raise ValueError('The image encoder requires camera input')
        if (calibration_hint or high_res_detail) and not camera_lift:
            raise ValueError('Calibration hints and high-resolution detail require the learned camera lift')
        if camera_lift:
            if camera_lift != 'learned' or not image_encoder or semantic_ground_detail:
                raise ValueError('The learned camera lift requires DINOv3 and the learned detail path')
            from learned_camera_lift import LearnedCameraLift
            self.camera_lift = LearnedCameraLift(len(CAMERAS),BEV_SIZE,calibration_hint,high_res_detail)
            detail_x,detail_y = plane(2*BEV_SIZE)
            self.register_buffer('detail_x',detail_x.contiguous(),persistent=False)
            self.register_buffer('detail_y',detail_y.contiguous(),persistent=False)
        if temporal_fusion:
            if temporal_fusion != 'learned_odom_proposal' or not self.camera_lift:
                raise ValueError('Learned temporal matching requires the learned camera lift')
            from learned_temporal_fusion import LearnedTemporalFusion
            self.history_match = LearnedTemporalFusion(24)
        if use_camera:
            if not self.camera_lift:
                grids, masks = camera_projection(calibration)
                self.register_buffer('projection', grids)
                self.register_buffer('visibility', masks)
            if image_encoder:
                if image_encoder['kind'] != 'dinov3':
                    raise ValueError(f'Unknown camera encoder: {image_encoder["kind"]}')
                from dinov3_camera import DINOv3CameraEncoder
                self.image = DINOv3CameraEncoder(image_encoder)
            else:
                self.image = nn.Sequential(conv(3, 8, 2), conv(8, 12, 2))
        x, y = plane()
        self.register_buffer('plane_x', x.contiguous())
        self.register_buffer('plane_y', y.contiguous())
        self.register_buffer('horizon', torch.tensor(SECONDS))
        if structured:
            bands = [(x >= low) & (x < high) & (y.abs() <= 1.7)
                     for low, high in ((3.4, 5.5), (5.5, 8.0), (8.0, 12.0), (12.0, 18.0))]
            self.register_buffer('corridor', torch.stack(bands))
            self.register_buffer('path_dt', torch.tensor([0.5, 0.5, 1.0, 1.0, 1.0]))
            # Keep longitudinal prediction small and spatially local to reduce scene memorization.
            self.speed_head = nn.Sequential(nn.Linear(10, 24), nn.SiLU(), nn.Linear(24, len(SECONDS)))
            nn.init.constant_(self.speed_head[-1].bias, 0.45)
        self.fuse = nn.Sequential(conv(17 if use_camera else 5, 24), conv(24, 24))
        self.temporal = nn.Sequential(conv(48, 24, 2), conv(24, 32, 2), conv(32, 32, 2), nn.Flatten())
        self.condition = nn.Sequential(nn.Linear(STATE_SIZE, 40), nn.SiLU(), nn.Linear(40, 32), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(32 * 16 + 32, 96), nn.SiLU(), nn.Dropout(0.12), nn.Linear(96, 18))
        self.topology_head = nn.Sequential(
            conv(48, 32),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=4, dilation=4), nn.GroupNorm(4, 32), nn.SiLU(),
            conv(32, 24), nn.Conv2d(24, 6, 1),
        ) if topology else None
        if semantic_ground_detail:
            if not semantic_vectors or not use_camera:
                raise ValueError('Ground detail needs calibrated cameras and a semantic head')
            grid, visible = camera_projection(calibration, 2 * BEV_SIZE, height_m=0.)
            self.register_buffer('ground_projection',grid,persistent=False)
            self.register_buffer('ground_visibility',visible,persistent=False)
        self.vector_head = SemanticVectorHead((X_RANGE, Y_RANGE),10 if semantic_ground_detail else 0) if semantic_vectors else None

    def motion_grid(self, motion, coordinates=None):
        dx, dy, yaw = [value[:, None, None] for value in motion.unbind(1)]
        c, s = yaw.cos(), yaw.sin()
        px,py = coordinates if coordinates is not None else (self.plane_x,self.plane_y)
        x = dx + c * px - s * py
        y = dy + s * px + c * py
        u = 2 * (y - Y_RANGE[0]) / (Y_RANGE[1] - Y_RANGE[0]) - 1
        v = 2 * (x - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]) - 1
        return torch.stack((u, v), dim=-1)

    def warp_old(self, old, motion, coordinates=None):
        return F.grid_sample(old, self.motion_grid(motion, coordinates), align_corners=False)

    def encode_camera_images(self, images):
        resized = F.interpolate(images, size=self.image.image_size[::-1], mode='bilinear',
                                align_corners=False, antialias=True)
        return self.image(resized)

    def camera_parameters(self, rig):
        if self.calibration_hint_config:
            from camera_calibration_hint import camera_parameters
            return camera_parameters(rig, CAMERAS).to(self.plane_x.device)
        return None

    @staticmethod
    def camera_parameter_frames(parameters, batch, time_steps):
        if parameters.ndim == 2:
            parameters = parameters[None, None].expand(batch, time_steps, -1, -1)
        elif parameters.ndim == 3:
            parameters = parameters[:, None].expand(-1, time_steps, -1, -1)
        return parameters.flatten(0, 1)

    def encode_spatial_bev(self, rgb, lidar, *, return_detail=False, camera_calibration=None,
                           calibration_target=None, view_features=None):
        spatial_input = lidar
        detail = None
        calibration_loss = None
        if self.use_camera:
            views = rgb.shape[1]
            images = rgb.flatten(0, 1).float() / 255
            if self.camera_lift:
                top, detail, calibration_loss = self.camera_lift(
                    images,self.encode_camera_images(images),spatial_input,views,return_detail,
                    camera_calibration,calibration_target,**({'view_features':view_features} if view_features is not None else {}))
            else:
                encoded = self.image(images)
                grid = self.image.projection_grid(self.projection) if self.image_encoder_config else self.projection
                grid = grid.repeat(len(lidar), 1, 1, 1)
                top = F.grid_sample(encoded, grid, align_corners=False).reshape(len(lidar), views, 12, BEV_SIZE, BEV_SIZE)
                mask = self.visibility[None, :, None]
                top = (top * mask).sum(1) / mask.sum(1).clamp_min(1)
            spatial_input = torch.cat((top, spatial_input), dim=1)
        return self.fuse(spatial_input), detail, calibration_loss

    def align_bev_history(self, bev, detail, motion, *, use_odometry_prior=False):
        if self.history_match:
            prior_available, prior_motion = None, None
            if use_odometry_prior and motion is not None:
                prior_available = motion.isfinite().all(dim=1)
                prior_motion = torch.where(prior_available[:, None], motion, 0.)
            identity_motion = self.plane_x.new_zeros((1, 3))
            prior_grid = self.motion_grid(prior_motion) if prior_motion is not None else None
            matched, alignment = self.history_match(bev[:, 0], bev[:, 1],
                self.motion_grid(identity_motion), prior_grid, prior_available)
        else:
            matched = self.warp_old(bev[:, 0], motion)
        shared = torch.cat((matched, bev[:, 1]), dim=1)
        if detail is not None:
            coordinates = self.detail_x, self.detail_y
            if self.history_match:
                prior_grid = self.motion_grid(prior_motion, coordinates) if prior_motion is not None else None
                previous = self.history_match.detail(detail[:, 0], self.motion_grid(identity_motion, coordinates),
                    prior_grid, alignment, prior_available)
            else:
                previous = self.warp_old(detail[:, 0], motion, coordinates)
            detail = torch.cat((detail[:,1],previous),dim=1)
        return shared, detail

    def encode_bev(self, rgb, lidar, motion, *, return_detail=False, use_odometry_prior=False,
                   camera_calibration=None, calibration_target=None):
        batch, time_steps = lidar.shape[:2]
        if self.calibration_hint_config and camera_calibration is not None:
            camera_calibration = self.camera_parameter_frames(camera_calibration,batch,time_steps)
        target = (self.camera_parameter_frames(calibration_target,batch,time_steps)
                  if calibration_target is not None else None)
        bev, detail, calibration_loss = self.encode_spatial_bev(
            rgb.flatten(0, 1) if self.use_camera else None, lidar.flatten(0, 1), return_detail=return_detail,
            camera_calibration=camera_calibration, calibration_target=target)
        paired_detail = detail.unflatten(0, (batch, time_steps)) if detail is not None else None
        shared, detail = self.align_bev_history(bev.unflatten(0, (batch, time_steps)), paired_detail, motion,
                                               use_odometry_prior=use_odometry_prior)
        if calibration_target is not None:
            if calibration_loss is None:
                raise ValueError('A calibration supervision target requires a camera hint input')
            return (shared,detail,calibration_loss) if return_detail else (shared,calibration_loss)
        return (shared,detail) if return_detail else shared

    def forward(self, rgb, lidar, motion, state, *, diagnostics=False, use_odometry_prior=False,
                camera_calibration=None):
        metis_bev = self.encode_bev(rgb, lidar, motion, use_odometry_prior=use_odometry_prior,
                                      camera_calibration=camera_calibration)
        return self.decode_drive(metis_bev,lidar,state,diagnostics=diagnostics)

    def drive_features(self, metis_bev, lidar, state):
        scene = self.temporal(metis_bev)
        speed_inputs = None
        if self.structured:
            points = lidar[:, 1, 1:3].amax(1)[:, None] * self.corridor
            corridor = torch.cat((points.amax((2, 3)), points.sum((2, 3)) / self.corridor.sum((1, 2))), dim=1)
            speed_inputs = torch.cat((corridor, state[:, 6:7] * state[:, 12:13], state[:, 12:13]), dim=1)
        return scene, speed_inputs

    def decode_drive_features(self, scene, speed_inputs, state):
        values = self.head(torch.cat((scene, self.condition(state)), dim=1))
        actions = torch.cat((values[:, :1].tanh(), values[:, 1:3].sigmoid()), dim=-1)
        raw = values[:, 3:].reshape(values.shape[0], len(SECONDS), 3)
        if self.structured:
            # A forward-only delivery vehicle integrates the predicted speed over its local path.
            speed_logits = self.speed_head(speed_inputs)
            if self.scene_conditioned_speed:
                speed_logits = speed_logits + raw[..., 2]
            speed = speed_logits.sigmoid() * 5.0
            x = (speed * self.path_dt).cumsum(1)
            y = raw[..., 1].tanh() * (0.85 * x)
            path = torch.stack((x, y, speed), dim=-1)
        else:
            path = torch.stack((raw[..., 0] * (self.horizon * 4.0), raw[..., 1] * (self.horizon * 2.0),
                                raw[..., 2].sigmoid() * 5.0), dim=-1)
        return actions, path

    def decode_drive(self, metis_bev, lidar, state, *, diagnostics=False):
        scene, speed_inputs = self.drive_features(metis_bev, lidar, state)
        actions, path = self.decode_drive_features(scene, speed_inputs, state)
        if diagnostics:
            topology = self.topology_head(metis_bev).sigmoid() if self.topology_head is not None else None
            return actions, path, topology
        return actions, path

    def predict_semantic_vectors(self, rgb, lidar, motion, *, camera_calibration=None):
        if self.vector_head is None:
            raise ValueError('This MetisBEV instance has no semantic vector head')
        return self.vector_head(self.vector_features(
            self.encode_bev(rgb,lidar,motion,camera_calibration=camera_calibration),rgb,lidar))

    def vector_features(self, bev, rgb, lidar):
        if not self.semantic_ground_detail:
            return bev
        batch, _, cameras, channels, height, width = rgb.shape
        image = rgb[:,1].reshape(batch*cameras,channels,height,width).float()/255
        luma = .30*image[:,0:1]+.59*image[:,1:2]+.11*image[:,2:3]
        contrast = (luma-F.avg_pool2d(luma,5,stride=1,padding=2,count_include_pad=False)).clamp_min(0)
        samples = F.grid_sample(torch.cat((image,luma,contrast),dim=1),self.ground_projection.repeat(batch,1,1,1),
                                align_corners=False)
        samples = samples.reshape(batch,cameras,5,2*BEV_SIZE,2*BEV_SIZE)
        mask = self.ground_visibility[None,:,None]
        pixels = (samples[:,:,:3]*mask).sum(1)/mask.sum(1).clamp_min(1)
        bright = (samples[:,:,3:]*mask).amax(1)
        ground = torch.cat((F.avg_pool2d(pixels,2),F.max_pool2d(bright,2)),dim=1)
        return torch.cat((bev,ground,lidar[:,1]),dim=1)
