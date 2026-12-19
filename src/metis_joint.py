"""Opt-in joint sensor / scene / recurrent mapping experiment. No action modules."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from metis_model import MapFusion
from metis_sensors import graph_logits
from metis_horizon import objective
from metis_joint_data import KINDS, RIG
from prepare_fusion5k import base_scene
from train_metis_native import restore as native_restore
from train_metis_horizon import restore as wide_restore
from train_temporal_scene import scene_losses
from town15_element_targets import SHAPES


def lane_field(graph):
    """Differentiable bilinear splat of measured proposals and directed endpoint support."""
    points = graph['center'].float()
    presence = graph['presence'].float().sigmoid()
    edges = graph['edges'].float().sigmoid()
    edges = edges * (1 - torch.eye(edges.shape[1], device=edges.device))
    outgoing = (edges * presence[:, None, :]).amax(-1)
    incoming = (edges * presence[:, :, None]).amax(1)
    d = F.normalize(torch.gradient(points, dim=2)[0], dim=-1, eps=.01)
    t = torch.arange(points.shape[2], device=points.device)
    w = presence[..., None].expand_as(points[..., 0])
    values = torch.stack((w, w*d[..., 0], w*d[..., 1],
                          w*outgoing[..., None]*(t == len(t)-1), w*incoming[..., None]*(t == 0)), -1)
    xy = (points-points.new_tensor([-8, -16])) / points.new_tensor([36/32, 1])-.5
    cell = xy.floor()[:, :, :, None] + xy.new_tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    weight = (1-(xy[:, :, :, None]-cell).abs()).prod(-1)
    weight = weight * ((cell >= 0) & (cell < 32)).all(-1)
    ix = (cell[..., 0]*32 + cell[..., 1]).long().clamp(0, 1023).flatten(1)
    v = (values[..., None, :] * weight[..., None]).reshape(len(points), -1, 5)
    buf = v.new_zeros((len(v), 1024, 5)).scatter_add(1, ix[..., None].expand_as(v), v)
    return (buf / buf[..., :1].clamp_min(1)).transpose(1, 2).reshape(len(v), 5, 32, 32)


class Joint(nn.Module):
    def __init__(self, *, gated=False):
        super().__init__()
        self.scene, self.cuts = base_scene()
        self.native = native_restore(Path('/native/fit'), 256, 8).bev.sensor
        self.compress = nn.Conv2d(16, 12, 4, stride=4)
        self.hint = nn.Conv2d(24, 8, 1)
        self.wide = wide_restore(Path('/horizon/fit'), 6)
        self.mix = nn.Conv2d(32, 24, 1)
        self.map = MapFusion()
        self.map.load_state_dict(torch.load('/v1/fusion.pt', map_location='cpu', weights_only=False)['model'])
        self.retain = nn.Conv2d(10, 1, 3, padding=1)
        self.detail_fusion = None
        if gated:
            from metis_detail import DetailFusion
            self.detail_fusion = DetailFusion(protected=gated in ('protected','query','camera','context','guarded'))
        self.query_refine = None
        if gated in ('query','camera','context','guarded'):
            from metis_query_refinement import QueryRefinement
            self.query_refine = QueryRefinement()
        self.camera_map = None
        if gated in ('camera','context','guarded'):
            self.scene.encoder.camera_lift.keep_view_context=(gated in ('context','guarded'))
            from metis_camera_map import CameraMapAttention
            if gated=='guarded':
                from guarded_camera_map import GuardedCameraMap
                self.camera_map=GuardedCameraMap()
            else:
                self.camera_map=CameraMapAttention()
        self.requires_grad_(True)
        # DINOv3 returns intermediate block outputs with norm=False. Its terminal norm is never called.
        self.scene.encoder.image.backbone.norm.requires_grad_(False)
        # The Town15 supervision manifest covers eight classes. Leave unsupported outputs untouched.
        for kind, head in self.scene.traffic.vector.outputs.items():
            if kind not in KINDS:
                head.requires_grad_(False)
        self.scene.encoder.image.cpu_bf16 = True
        self.register_buffer('rig', self.scene.encoder.camera_parameters(RIG), persistent=False)
        assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in self.modules())

    def integrate(self, current, prior, steps, memory):
        # Only evidence can be written here. The fused output and SD never feed back as observations.
        history = []
        for i in range(len(current)):
            old = prior[i:i+1] if memory is None else self.warp(memory, steps[i:i+1])
            history.append(old)
            now = current[i:i+1]
            retain = .92*self.retain(torch.cat((now, old), 1)).sigmoid()
            memory = now + retain*(1-now[:, :1].clamp(0, 1))*old
        return torch.cat(history), memory

    def warp(self, field, motion):
        x = self.scene.encoder.warp_old(field.float(), motion.float())
        c, s = motion[:, 2, None, None].cos(), motion[:, 2, None, None].sin()
        return torch.stack((x[:, 0], c*x[:, 1]+s*x[:, 2], c*x[:, 2]-s*x[:, 1], x[:, 3], x[:, 4]), 1)

    def forward(self, x, memory=None):
        enc = self.scene.encoder
        back, motion = x['back'], x['motion']
        old, now = back.unbind(1)
        rgb = x['rgb']
        sources = getattr(self, 'source_map', None)
        per_camera=[] if self.camera_map is not None or sources is not None else None
        params=x.get('coarse',self.rig.expand(len(rgb),-1,-1))
        spatial, detail, _ = enc.encode_spatial_bev(rgb, x['lidar'].float(), return_detail=True,
                                                    camera_calibration=params,view_features=per_camera)
        raw = x['native'].permute(0, 3, 1, 2).float()/255.
        native = F.silu(self.native(raw))
        compressed = self.compress(native)
        branch = self.detail_fusion
        if branch is None:
            detail = detail + .1*compressed
        else:
            encoded = branch.encode(detail, native, compressed)
        hint = F.adaptive_avg_pool2d(self.hint(spatial), (18, 16)).tanh()
        hint = F.pad(hint, (8, 8, 12, 14)).permute(0, 2, 3, 1)*120
        logits, wide_features = self.wide.encode(x['wide'], hint)
        context = self.mix(wide_features[1][:, :, 12:30, 8:24])
        spatial = spatial + .05*F.interpolate(context, (32, 32), mode='bilinear', align_corners=False)
        # No dependency on previous frames, odometry or SD on this path.
        if branch is None:
            pair = torch.stack((spatial, spatial), 1)
            fine_pair = torch.stack((detail, detail), 1)
            single, fine = enc.align_bev_history(pair, fine_pair, motion.new_zeros((len(rgb), 3)),
                                                 use_odometry_prior=True)
        else:
            ids = torch.arange(len(rgb), device=rgb.device)
            single, pack = branch.align(enc, spatial, encoded, ids, ids, motion.new_zeros((len(rgb), 3)))
            single, fine = branch(single, pack)
        returns = x['returns'][now].float()
        direct = self.scene.decode(single[now], fine[now], returns)
        if self.query_refine is not None:
            direct['traffic']['lanes'] = self.query_refine(direct['traffic']['lanes'],native[now],pack[now])
        current = lane_field(direct['traffic']['lanes'])
        prior = None
        if memory is None:
            j = old[:1]
            first = graph_logits(self.scene, single[j], fine[j])
            if self.query_refine is not None:
                first = self.query_refine(first,native[j],pack[j])
            prior = self.warp(lane_field(first), motion[:1])
            prior = prior * (j != now[:1]).float().view(1, 1, 1, 1)
        previous=None
        if (self.camera_map is not None or sources is not None) and memory is not None:
            if memory.shape[1]>5:
                previous=memory[:,5:]
            memory=memory[:,:5]
        history, memory = self.integrate(current, prior, x['step'], memory)
        if branch is None:
            shared, detail = enc.align_bev_history(spatial[back], detail[back], motion, use_odometry_prior=True)
            bank = detail
        else:
            shared, bank = branch.align(enc, spatial, encoded, old, now, motion)
            shared, detail = branch(shared, bank)
        camera=None
        if self.camera_map is not None:
            coarse=params[now].float()
            if self.training and 'coarse' not in x:
                coarse=self.camera_map.augment(coarse)
            camera=self.camera_map(enc,per_camera[0][now],coarse,x['lidar'][now].float(),
                                   history,x['step'],previous)
            memory=torch.cat((memory,camera['memory']),1)
            if not self.training:
                camera.update(prior_shared=shared,sensor=native[now],current=current)
            if not hasattr(self.camera_map,'refine'):
                shared=shared+camera['delta']
        update = None
        if sources is not None:
            update = sources(enc, per_camera[0][now], params[now], x, previous)
            memory = torch.cat((memory, update['memory']), 1)
            shared = shared + update['delta']
        features = self.map(shared, torch.stack((current, history, x['sd']), 1))
        fused = self.scene.decode(features, detail, returns)
        if self.query_refine is not None:
            fused['traffic']['lanes'] = self.query_refine(fused['traffic']['lanes'],native[now],bank)
        if hasattr(self.camera_map,'refine'):
            before=fused['traffic']['lanes']
            if not self.training:
                camera['before_read']=before
            fused['traffic']['lanes']=self.camera_map.refine(before,camera)
        return dict(direct=direct, fused=fused, memory=memory, history=history, hint=hint[now],
                    **({'sources': update} if update is not None else {}),
                    temporal=shared, detail=detail, bank=bank,camera=camera,
                    weights=encoded[2][now] if branch is not None else None,
                    wide=logits[now], wide_features=tuple(v[now] for v in wide_features))

    def losses(self, out, x, y):
        def loss(part):
            return scene_losses(out[part], y, KINDS, {k: SHAPES[k] for k in KINDS},
                                vector_head=self.scene.traffic.vector)
        terms = loss('fused')
        terms['direct'] = .4*sum(loss('direct').values())
        if self.camera_map is not None and self.training:
            cam=out['camera']
            valid=cam['valid'].float()
            err=(cam['adjusted'][...,:7]-self.rig[None,:,:7])/self.camera_map.units
            if hasattr(self.camera_map,'refine'):
                from guarded_camera_map import connection_geometry
                terms['connected_geometry']=connection_geometry(out['fused']['traffic']['lanes'],y)
                err=err[...,3:4]
                # Suppress corrections when the reported angle was already precise.
                valid=valid*(1+2*((cam['coarse'][...,3:4]-self.rig[None,:,3:4]).abs()<.001))
            terms['calibration']=.2*(F.smooth_l1_loss(err,torch.zeros_like(err),reduction='none',
                    beta=.25).mean(-1,keepdim=True)*valid).sum()/valid.sum().clamp_min(1.)
        if 'keys' in y:
            # The positive keys select supervised terms only. Both passes score the entire area.
            wide, _ = objective(self.wide, x['wide'][x['back'][:, 1]], out['hint'].float(),
                                y['keys'], y['labels'])
            terms['wide'] = .25*wide
        return terms
