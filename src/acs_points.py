"""Synchronous ACS experiment. Teacher samples exist only on the training side."""
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lidar_camera_alignment import project
from metis_joint_data import Clip, Sensors, CAMERAS, RIG, splits
from town15_fit_cache import atomic_json
from town15_scene_targets import outside_vehicle

ROOT = Path('/joint')
WEB = ROOT/'viewer'
SOURCE = Path('/reference')
CACHE = ROOT/'cl'
SEED = 21233


def manifest():
    spec = json.loads((SOURCE/'experiment.json').read_bytes())
    assert spec['start'] == 54784 and spec['end'] == 55040 and len(spec['windows']) == 256
    with (SOURCE/'start.pt').open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == spec['sha']
    train, dev = splits()
    by_tag = {e['tag']:e for e in train}
    assert all(t in by_tag and 0 <= a < b <= by_tag[t]['end']-by_tag[t]['begin']
               for t,a,b in spec['windows'])
    assert not set(by_tag).intersection(e['tag'] for e in dev)
    return spec, by_tag, dev


def cloud_xyz(cloud):
    raw = outside_vehicle(cloud).copy()
    m = RIG['lidar']['mount']
    assert not any(m.get(k,0) for k in ('roll_deg','pitch_deg','yaw_deg'))
    raw[:,:3] += np.array(m['xyz_m'], 'f4')
    return raw


def read_cloud(clip, i):
    return cloud_xyz(np.load(clip.folder/clip.rows[i]['files']['lidar'], allow_pickle=False))


def pillars(pc):
    cell = (pc[:,:2]-np.array([-8,-16],'f4'))/np.array([36/32,1],'f4')
    ix = np.floor(cell).astype('i8')
    use = ((ix>=0)&(ix<32)).all(1)
    xy = cell[use]-ix[use]-.5
    p = pc[use]
    # Preserve height and intensity before any pillar aggregation.
    feat = np.column_stack((p / np.array([28,16,3,1]),xy,np.linalg.norm(p[:,:2],axis=1)/32))
    return np.flatnonzero(use), feat.astype('f4'), ix[use,0]*32+ix[use,1]


def point_batch(clip, frames, device):
    items = [pillars(read_cloud(clip, i)) for i in frames]
    feats = np.concatenate([a[1] for a in items])
    cells = np.concatenate([a[2] + 1024*i for i,a in enumerate(items)])
    return torch.from_numpy(feats).to(device), torch.from_numpy(cells).to(device)


def targets(pc, *, all_views=False):
    # The soft surface test is only a proxy for visibility. Z-buffer all points
    # before filtering to the core, so even a nearer non-core surface can veto.
    idx = pillars(pc)[0]
    if all_views:
        quality_grid = np.zeros((len(idx),4),'f4')
        samples = np.zeros((len(idx),4,2),'f4')
    best = np.zeros(len(idx),'f4')
    cam = np.zeros(len(idx),'i8')
    grid = np.zeros((len(idx),2),'f4')
    for j,name in enumerate(CAMERAS):
        c = RIG[name]
        u,v,z = (a[0] for a in project(pc[:,:3], c, [c['mount']['yaw_deg']]))
        width,height = (int(c['attributes']['image_size_'+a]) for a in 'xy')
        assert (width,height)==(480,270)
        ok = (z>.5)&(u>=0)&(u<width)&(v>=0)&(v<height)
        depth = np.full((height+3)//4*((width+3)//4),np.inf,'f4')
        ix = (v//4).astype(int)*((width+3)//4)+(u//4).astype(int)
        np.minimum.at(depth,ix[ok],z[ok])
        visible = ok.copy()
        visible[ok] &= z[ok] <= depth[ix[ok]]+.25
        # Bilinear 480x270 -> 384x216 followed by 8 px of bottom padding.
        gx = 2*(u+.5)/width-1
        gy = 2*(v+.5)*216/(height*224)-1
        valid = visible & (abs(gx)<=1-1/24) & (abs(gy)<=1-1/14)
        quality = ((1-.5*abs(gx))*valid)[idx]
        if all_views:
            quality_grid[:,j] = quality
            samples[:,j] = np.column_stack((gx,gy))[idx]
            continue
        take = quality>best
        grid[take] = np.column_stack((gx,gy))[idx[take]]
        best[take] = quality[take]
        cam[take] = j
    if all_views:
        return quality_grid,samples
    # Single target per physical return. Limit teacher cost, not inference candidates.
    good = np.flatnonzero(best>0)
    if len(good)>512:
        good = good[np.linspace(0,len(good)-1,512,dtype=int)]
    return good,cam[good],grid[good],best[good],len(idx)


class Points(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(7,48),nn.LayerNorm(48),nn.SiLU(),
                                    nn.Linear(48,32),nn.LayerNorm(32),nn.SiLU())
        self.distill = nn.Sequential(nn.Linear(32,64),nn.SiLU(),nn.Linear(64,384))

    def forward(self, xyz, cell, n):
        f = self.encode(xyz)
        data = torch.cat((f,torch.ones_like(f[:,:1])),1).float()
        s = data.new_zeros((n*1024,33)).index_add(0,cell,data)
        p = s[:,:32]/s[:,32:].clamp_min(1)
        field = lambda x:x.view(n,32,32,-1).permute(0,3,1,2).contiguous()
        return f, field(p), field(s[:,32:]>0)

    def loss(self, f, target):
        assert len(f)==target['points']
        i = target['index'].to(f.device)
        if not len(i):
            return f.sum()*0
        truth = target['value'].to(f.device).float().detach()
        w = target['weight'].to(f.device)
        pred = self.distill(f[i]).float()
        return ((1-F.cosine_similarity(pred,truth))*w).sum()/w.sum().clamp_min(1.e-6)


@torch.no_grad()
def teach(teacher,clip,a,b):
    # Independent frozen teacher, never a copy of the moving student's activations.
    import cv2
    rgb = np.stack([cv2.imread(str(clip.folder/r['files'][key]))[:,:,::-1]
                    for r in clip.rows[a:b] for key in CAMERAS])
    batch = torch.from_numpy(rgb).permute(0,3,1,2).float()/255
    small = F.interpolate(batch, (216,384), mode='bilinear',align_corners=False,antialias=True)
    _, maps = teacher(small,return_semantics=True)
    maps = maps.float()
    assert maps.shape == ((b-a)*4,384,14,24) and not maps.requires_grad
    pos, weight, values = [], [], []
    num = 0
    for i in range(a,b):
        ids,view,grid,w,count = targets(read_cloud(clip,i))
        for j in range(4):
            k = view==j
            if not k.any():
                continue
            q = torch.from_numpy(grid[k])[None,None]
            sample = F.grid_sample(maps[(i-a)*4+j][None],q,align_corners=False)[0,:,0].T
            values.append(F.normalize(sample,dim=1).half())
            pos.append(torch.from_numpy(ids[k]+num))
            weight.append(torch.from_numpy(w[k]))
        num += count
    return dict(index=torch.cat(pos) if pos else torch.empty(0,dtype=torch.long),
                value=torch.cat(values) if values else torch.empty(0,384),
                weight=torch.cat(weight) if weight else torch.empty(0),
                points=num, sha=clip.e['sha'],start=a,end=b)


def prepare(count):
    from prepare_fusion5k import base_scene
    torch.manual_seed(SEED)
    torch.set_num_threads(6)
    CACHE.mkdir(exist_ok=True)
    spec, train, _ = manifest()
    model = base_scene()[0].encoder.image
    state = torch.load(SOURCE/'start.pt',map_location='cpu',weights_only=True)['model']
    prefix = 'scene.encoder.image.'
    model.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)})
    model.cpu_bf16 = True
    model.requires_grad_(False).eval()
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    sensor, clip = Sensors(), None
    total = samples = empty = 0
    for k,(tag,a,b) in enumerate(spec['windows'][:count]):
        if clip is None or clip.e['tag'] != tag:
            clip = Clip(train[tag],sensor,inputs_only=True)
            rows = [json.loads(line) for line in (clip.folder/'samples.jsonl').read_bytes().splitlines()]
            for r in rows:
                times = [r['capture_times_s'][key] for key in (*CAMERAS,'lidar')]
                assert max(times)-min(times)<1.e-5 and abs(times[0]-r['sim_time_s'])<1.e-5
        path = CACHE/f'{k:03}.pt'
        if not path.exists():
            data = teach(model,clip,a,b)
            data['teacher'] = spec['sha']
            torch.save(data,path.with_suffix('.part'))
            path.with_suffix('.part').replace(path)
        else:
            data = torch.load(path,weights_only=True)
        assert (data['teacher'],data['sha'],data['start'],data['end'])==(spec['sha'],clip.e['sha'],a,b)
        assert torch.isfinite(data['value']).all()
        samples += b-a
        total += len(data['index'])
        empty += int(not len(data['index']))
        if k==0:
            xyz,cells = point_batch(clip,range(a,b),'cpu')
            net = Points()
            opt = torch.optim.AdamW(net.parameters(),lr=1.e-3)
            curve = []
            for _ in range(12):
                opt.zero_grad(set_to_none=True)
                f,g,m = net(xyz,cells,b-a)
                loss = net.loss(f,data)
                loss.backward()
                assert not any(p.grad is not None for p in model.parameters())
                assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.norm()>0 for p in net.parameters())
                opt.step()
                curve.append(loss.item())
            assert curve[-1]<curve[0]
            print('P1 smoke',tag,a,b,curve,flush=True)
        result = dict(teacher=spec['sha'],frames=samples,batches=k+1,pairs=total,empty=empty,
                      pilot=curve,updated=time.time())
        atomic_json(WEB/'targets.json',result)
        if (k+1)%32==0 or k+1==count:
            print(k+1,samples,total,empty,flush=True)


if __name__=='__main__':
    prepare(int(sys.argv[1]) if len(sys.argv)>1 else 256)
