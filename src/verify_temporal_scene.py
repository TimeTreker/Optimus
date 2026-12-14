"""Check raw Town15 inputs, temporal alignment and gradients without running a planner."""
from pathlib import Path

import numpy as np
import torch

from bev_policy import camera_size, relative_pose
from image_semantics import ImageSegmentationHead
from town15_fit_cache import atomic_json
from town15_scene_cache import read_rows
from town15_scene_targets import arguments, read
from train_bev import read_sensors
from train_temporal_scene import SceneScores, build, decode, forward, scene_losses, weights
from train_town15_full_fit import CachedFrames


def verify(args):
    torch.set_num_threads(5)
    torch.manual_seed(912)
    cache = CachedFrames(args.cache)
    folder = args.output/'extra-smoke-v2'
    arrays = {p.stem:np.load(p,mmap_mode='r') for p in folder.glob('*.npy')}
    i = len(arrays['frame'])-1
    before = int(arrays['previous'][i])
    assert i > before and arrays['route'][before] == arrays['route'][i]
    rig = cache.manifest['sensor_rig']
    route = read(args.output/'inventory.json')['routes'][int(arrays['route'][i])]
    data = Path(route['directory'])
    rows,_ = read_rows(data,route['samples_sha256'],route['masks'])
    size = camera_size(weights(args.checkpoint))
    sensors = [read_sensors(data, rows[k], rig, True, size) for k in (before,i)]
    rgb,lidar = (torch.from_numpy(np.stack(values))[None] for values in zip(*sensors))
    batch = {k:torch.tensor(v[[i]]) for k,v in arrays.items()}
    for key in ('bev','detail'):
        batch[key] = torch.tensor(arrays[key][[before,i]]).float()[None]
    stop = cache.kinds.index('stop_line')
    batch['cells'][:,stop] = batch['paint_cells']
    batch['points'][:,stop,:,:2] = batch['paint_points']
    model,cuts = build(args)
    if args.trained:
        saved = weights(args.trained)
        cuts = model.restore_scene(saved)
    assert model.prior
    assert not any(hasattr(model.encoder,k) for k in ('head','condition','speed_head','temporal'))
    segment = weights(args.segment)
    if segment['map_sha256'] != cache.manifest['map_sha256']:
        raise ValueError('Wrong image segmentation map')
    model.segment = ImageSegmentationHead.from_checkpoint(segment).requires_grad_(False)
    model.eval()
    model.encoder.image.cpu_bf16 = True
    model.segment.encoder.cpu_bf16 = True
    motion = torch.from_numpy(relative_pose(rows[before],rows[i]))[None]
    assert torch.equal(motion,batch['motion'])
    returns = batch['returns'].float()
    hints = model.encoder.camera_parameters(rig)
    with torch.inference_mode():
        out = model(rgb,lidar,motion,returns,calibration=hints)
        shapes = {k:list(v.shape) for k,v in out.items() if torch.is_tensor(v)}
        shapes['image'] = list(out['segmentation']['semantic'].shape)
        shapes['topology'] = list(out['traffic']['topology'].shape)
        assert shapes['image'] == [1,4,17,270,480]
        assert shapes['occupancy'] == [1,3,64,64]
        assert set(cuts) == set(cache.kinds)
        assert all(torch.isfinite(x).all() for x in out['segmentation'].values())
        full = forward(model,batch)
        def compare(a,b):
            return float((a['traffic']['topology']-b['traffic']['topology']).abs().mean())
        diff = compare(out,full)
        if diff > .01:
            raise ValueError(f'Cached and raw sensor predictions diverge: {diff}')
        model.segment = None
        no_cam = model(torch.zeros_like(rgb),lidar,motion,returns,calibration=hints)
        no_laser = model(rgb,torch.zeros_like(lidar),motion,torch.zeros_like(returns),calibration=hints)
        no_yaw = motion.clone()
        no_yaw[:,2] = 0.
        no_gyro = forward(model,dict(batch,motion=no_yaw))
        changes = dict(no_rgb=compare(out,no_cam), no_lidar=compare(out,no_laser), gyro_z_zero=compare(full,no_gyro))
        assert all(v > 0. for v in changes.values()), changes
        scores = SceneScores(cache.kinds,cuts)
        scores.update(out,batch)
        objects,_ = decode(model,out,cuts)
        scores.paint(objects,batch,cuts)
    model.train()
    model.encoder.eval()
    model.encoder.history_match.train()
    output = forward(model,batch)
    losses = scene_losses(output,batch,cache.kinds,cache.shapes)
    sum(losses.values()).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),4.,error_if_nonfinite=True)
    gradients = {}
    for k,m in [('history',model.encoder.history_match),('vectors',model.traffic.vector),('graph',model.traffic.graph),
                ('topology',model.traffic.raster),('free',model.space),('occupancy',model.occupancy),
                ('future',model.forecast),('divider',model.virtual_divider)]:
        gradients[k] = sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)
    assert all(v > 0. for v in gradients.values()), gradients
    report = dict(route=route['route'],frame=int(arrays['frame'][i]),motion=motion.tolist(),shapes=shapes,
                  traffic_classes=list(cuts),topology_logit_mean_absolute_change=changes,
                  raw_cache_difference=diff,gradients=gradients)
    print(report,flush=True)
    atomic_json(args.output/('verification-trained.json' if args.trained else 'verification-v2.json'),report)


if __name__=='__main__':
    parser = arguments()
    parser.add_argument('--segment',type=Path,required=True)
    parser.add_argument('--trained',type=Path)
    verify(parser.parse_args())
