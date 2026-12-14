"""Encode physical Town15 captures with no route inputs or driving targets."""
from bisect import bisect_left, bisect_right
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from bev_policy import camera_size, lidar_grid, plane, relative_pose
from export_road_context import RoadContext
from freespace_targets import FreespaceTargets
from lane_graph_targets import LaneGraphTargets
from town15_element_targets import Town15ElementTargets, SHAPES
from town15_fit_cache import GRAPH_PATHS, atomic_json
from town15_scene_targets import (SceneTargets, VECTOR_SIZE, arguments, read, reviewed_paint, sensor_motion,
                                  verify_sources, EGO_FILTER, require_van, ego_cells)
from traffic_vectors import MAX_OBJECTS
from train_bev import read_camera_images
from train_town15_elements import record_targets
from train_town15_full_fit import CachedFrames
from train_temporal_scene import build, digest, weights


@lru_cache(maxsize=4)
def read_rows(folder, expected, masks):
    data = (folder/'samples.jsonl').read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'Capture changed after auditing: {folder}')
    rows = [json.loads(line) for line in data.splitlines()]
    require_van(read(folder/'manifest.json'))
    sensor_motion(rows, masks=masks)
    return rows, [row['sim_time_s'] for row in rows]


class SceneFrames(SceneTargets):
    def __init__(self, args, base, inventory):
        context = RoadContext(args.map.read_text())
        coverage = read(args.coverage)
        if not (inventory['map_sha256'] == context.map_sha256 == coverage['map_sha256'] == base.manifest['map_sha256']):
            raise ValueError('Mixed map fingerprints')
        self.surface = FreespaceTargets(context, coverage)
        self.instances = reviewed_paint(args, context.map_sha256)
        self.centers = torch.stack(plane(VECTOR_SIZE), -1).numpy()
        self.rig = base.manifest['sensor_rig']
        self.elements = Town15ElementTargets(context, coverage=coverage)
        self.graph = LaneGraphTargets(context, points=base.manifest['points'], coverage=coverage)
        self.queries = base.manifest['queries']
        self.included = [tuple(SHAPES).index(kind) for kind in base.kinds]
        self.image_size = camera_size(weights(args.checkpoint))
        self.routes = inventory['routes']
        self.offsets = np.cumsum([0]+[r['samples'] for r in self.routes]).tolist()

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, index):
        route = bisect_right(self.offsets,index)-1
        item = self.routes[route]
        folder = Path(item['directory'])
        rows,times = read_rows(folder, item['samples_sha256'], item['masks'])
        position = index-self.offsets[route]
        row = rows[position]
        prior = max(0, bisect_right(times,times[position]-.32,hi=position)-1)
        t = times[position]+1.
        ahead = bisect_left(times, t-.045)
        future = rows[ahead] if ahead < len(rows) and abs(times[ahead]-t) < .05 else None
        graph = self.graph(row['label_pose'])
        count = len(graph['center'])
        layout = np.zeros((self.queries,3,self.graph.points,2),np.float16)
        links = np.zeros((2,self.queries,self.queries),bool)
        if count <= self.queries:
            for i,key in enumerate(GRAPH_PATHS):
                layout[:count,i] = graph[key].numpy()
            for i,key in enumerate(('known','edges')):
                links[i,:count,:count] = graph[key].numpy()
        cloud, fields = self.frame_fields(folder, row, future, layout[:count].astype(np.float32))
        fields['supported'] = fields['supported'] and count <= self.queries
        reference = [record for record in self.elements.frame(row) if record['kind'] != 'stop_line']
        _,cells,points,styles = record_targets(reference,self.centers)
        fields.update(previous=np.int32(self.offsets[route]+prior),frame=np.int64(row['frame']),route=np.int32(route),
                      motion=relative_pose(rows[prior],row),lane_count=np.uint8(min(count,self.queries)),
                      lane_geometry=layout,lane_links=links,cells=cells[self.included],
                      points=points[self.included],styles=styles[self.included])
        return read_camera_images(folder,row,self.image_size),lidar_grid(cloud,self.rig['lidar']['mount']),fields


def prepare(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    base = CachedFrames(args.cache)
    verify_sources(args,base)
    inventory = read(args.output/'inventory.json')
    if not (args.smoke or args.prior_only) and inventory['training'] < inventory['target']:
        raise ValueError('Collect additional Town15 frames before locking the training set')
    prior = [item for item in inventory['routes'] if not item['masks']]
    if prior != inventory['routes'][:len(prior)]:
        raise ValueError('Unexpected archive order')
    prior_hash = sha256(json.dumps(prior,sort_keys=True).encode()).hexdigest()
    if args.prior_only:
        inventory = dict(inventory,routes=prior)
    out = args.output/('extra-smoke-v2' if args.smoke else 'prior-v2' if args.prior_only else 'extra')
    out.mkdir(exist_ok=True)
    status = out/'progress.json'
    signature = dict(inventory=prior_hash if args.prior_only else digest(args.output/'inventory.json'),
                     checkpoint=digest(args.checkpoint),
                     smoke=args.smoke,ego_filter=EGO_FILTER)
    progress = read(status) if status.exists() else dict(identity=signature, frames=0)
    if progress['identity'] != signature:
        raise ValueError('Incompatible cached data')
    if (out/'complete.json').exists():
        print('Cache complete',read(out/'complete.json'))
        return
    source = SceneFrames(args,base,inventory)
    n = min(args.smoke,len(source)) if args.smoke else len(source)
    current = progress['frames']
    if n <= 0:
        raise ValueError('Empty training partition')
    prefix = args.output/'prior-v2'
    if not (args.smoke or args.prior_only or current) and (prefix/'complete.json').is_file():
        info = read(prefix/'complete.json')
        if (info['identity'] != dict(signature,inventory=prior_hash) or
                info['frames'] != sum(r['samples'] for r in prior)):
            raise ValueError('Prior physical recordings changed')
        current = info['frames']
        for p in sorted(prefix.glob('*.npy')):
            src = np.load(p,mmap_mode='r')
            dst = np.lib.format.open_memmap(out/p.name,mode='w+',dtype=src.dtype,shape=(n,*src.shape[1:]))
            dst[:current] = src
            dst.flush()
        progress = dict(identity=signature,frames=current)
        atomic_json(status,progress)
        print('Reused verified physical captures',current,flush=True)
    model,_ = build(args)
    encoder = model.encoder.eval().to(args.device)
    encoder.image.cpu_bf16 = args.device == 'cpu'
    calibration = encoder.camera_parameters(source.rig)
    loader = DataLoader(Subset(source,range(current,n)), batch_size=args.batch_size, num_workers=args.workers,
                        pin_memory=args.device=='cuda')
    arrays = {}
    start = time.monotonic()
    print('Encoding',current,n,flush=True)
    with torch.inference_mode():
        for step,(rgb,lidar,fields) in enumerate(loader):
            hints = None if calibration is None else calibration.expand(len(rgb),-1,-1)
            bev,detail,_ = encoder.encode_spatial_bev(rgb.to(args.device),lidar.to(args.device),
                                                       return_detail=True,camera_calibration=hints)
            fields.update(bev=bev.half().cpu(),detail=detail.half().cpu())
            end = current+len(rgb)
            for k,tensor in fields.items():
                values = tensor.numpy()
                if k not in arrays:
                    arrays[k] = np.lib.format.open_memmap(out/(k+'.npy'),mode='r+' if progress['frames'] else 'w+',
                                                           dtype=values.dtype,shape=(n,*values.shape[1:]))
                if k in ('bev','detail') and not np.isfinite(values).all():
                    raise ValueError('Nonfinite spatial features')
                arrays[k][current:end] = values
            current = end
            if step%128 == 0 or current == n:
                for array in arrays.values():
                    array.flush()
                atomic_json(status,dict(identity=signature,frames=current))
                print('encoded',current,'/',n,'seconds',round(time.monotonic()-start,1),flush=True)
    available = np.load(out/'supported.npy',mmap_mode='r')
    state = np.load(out/'state.npy',mmap_mode='r')
    exclusion = ego_cells(source.rig['lidar'])
    if state[:,exclusion].any():
        raise ValueError('Training cache has occupancy labels inside the vehicle')
    count = int(available.sum())
    print('valid extra',count,'of',n,flush=True)
    if not (args.smoke or args.prior_only) and inventory['expert_train']+count < inventory['target']*.995:
        raise ValueError('Insufficient verified training examples')
    atomic_json(out/'complete.json',dict(identity=signature,frames=n,supported=count))


if __name__=='__main__':
    parser=arguments()
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--smoke',type=int,default=0)
    parser.add_argument('--prior-only',action='store_true')
    prepare(parser.parse_args())
