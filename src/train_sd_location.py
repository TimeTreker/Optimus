"""Train the auxiliary SD head only on path-disjoint training recordings."""
import json
from hashlib import sha256
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial import cKDTree
from sd_location_head import features, encoder, RoadHead, H, W, X0, Y0, direction, BASE_SHA
from topology_location import rot, metric

ROOT = Path('/runexp')


def read(path):
    return json.loads(Path(path).read_bytes())


class RoadTargets:
    def __init__(self, roads):
        paths = [np.array(g['p']) for g in roads['groups']]
        p, tangent, multi = [], [], []
        for g, path in zip(roads['groups'], paths):
            s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
            t = np.arange(.05,s[-1],.45)
            pos = np.column_stack([np.interp(t,s,q) for q in path.T])
            if len(pos) < 2:
                continue
            p.extend(pos)
            tangent.extend(np.gradient(pos,axis=0))
            multi.extend([g['count']>1]*len(pos))
        self.p, self.u = np.array(p), np.array(tangent)
        self.multi = np.array(multi, 'f4')
        self.join = np.array([(paths[a][-1]+paths[b][0])*.5 for a,b in roads['links']])
        self.tree, self.jtree = cKDTree(self.p), cKDTree(self.join)

    def render(self, xy, yaw):
        ids = np.asarray(self.tree.query_ball_point(xy,50),int)
        js = np.asarray(self.jtree.query_ball_point(xy,50),int)
        p = (self.p[ids]-xy) @ rot(yaw) - [X0,Y0]
        i,j = np.floor(p).astype(int).T
        valid = (i>=0)&(i<H)&(j>=0)&(j<W)
        i,j,ids = i[valid],j[valid],ids[valid]
        a,b,w = direction(self.u[ids] @ rot(yaw))
        z = np.zeros((10,H,W),'f4')
        np.maximum.at(z,(a,i,j),1-w)
        np.maximum.at(z,(b,i,j),w)
        np.maximum.at(z[9],(i,j),self.multi[ids])
        p = (self.join[js]-xy) @ rot(yaw) - [X0,Y0]
        i,j = np.floor(p).astype(int).T
        valid = (i>=0)&(i<H)&(j>=0)&(j<W)
        z[8,i[valid],j[valid]] = 1.
        z = cv2.GaussianBlur(z.transpose(1,2,0),(5,5),.9).transpose(2,0,1)*2.2
        z[8] *= 2.5
        return np.rint(z.clip(0,1)*255).astype('u1')


def selection(pilot):
    train = read('/split.json')
    assert train['locked'] == 6
    inv = read('/out/inventory.json')
    dev = read('/manifest.json')
    assert dev['map'] == inv['map_sha256'] == read('/roads.json')['source']
    paths = {c['path'] for c in dev['clips']}
    seen = set(paths)
    jobs = []
    # One recording per training path. A separate slice of paths for calibration.
    for tag in np.random.default_rng(1227).permutation(sorted(s for s in train['tags'] if s.startswith('scale-'))):
        record = inv['routes'][int(tag.split('-')[1])]
        if record['path_id'] in seen or record['path_id'] is None:
            continue
        assert record['min_distance_m'] >= 68
        seen.add(record['path_id'])
        jobs.append(dict(tag=str(tag), **record))
    n,m = (5,2) if pilot else (336,48)
    assert len(jobs)>=n+m
    return jobs[:n],jobs[n:n+m]


def prepare(pilot):
    import carla
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    base = ROOT/('pilot' if pilot else 'fit')
    base.mkdir()
    xodr = Path('/town.xodr').read_bytes()
    data = read('/roads.json')
    assert sha256(xodr).hexdigest()==data['source']
    town = carla.Map('Town15',xodr.decode())
    sd = RoadTargets(data)
    net = encoder()
    train,val = selection(pilot)
    (base/'split.json').write_text(json.dumps(dict(train=train,cal=val)))
    for key, jobs in [('train',train),('cal',val)]:
        count = (16 if pilot else 32)*len(jobs)
        x = np.lib.format.open_memmap(base/(key+'-x.npy'),'w+','float16',(count,56,28,24))
        y = np.lib.format.open_memmap(base/(key+'-y.npy'),'w+','uint8',(count,10,H,W))
        k = 0
        for j,rec in enumerate(jobs):
            path = Path(rec['directory'])/'samples.jsonl'
            stream = path.read_bytes()
            assert sha256(stream).hexdigest()==rec['samples_sha256']
            lines = stream.splitlines()
            ids = np.linspace(0,len(lines)-1,count//len(jobs),dtype=int)
            assert len(ids)==len(set(ids))
            with np.load('/shards/'+rec['tag']+'.npz',allow_pickle=False) as z:
                assert z['sha'].item()==rec['samples_sha256']
                assert z['grid'].shape[0]==len(lines)
                obs = z['grid'][ids]
            x[k:k+len(ids)] = features(net, torch.from_numpy(obs)).numpy()
            for idx in ids:
                r = json.loads(lines[idx])['label_pose']
                g = town.transform_to_geolocation(carla.Location(*r['xyz_m']))
                y[k] = sd.render(metric(g.latitude,g.longitude),r['yaw_rad'])
                k += 1
            if j%40==0:
                print('prepared',key,j+1,'/',len(jobs),flush=True)
        assert k==count and np.isfinite(x[:16]).all()
        x.flush()
        y.flush()


def fit(pilot):
    torch.set_num_threads(8)
    torch.manual_seed(1227)
    root = ROOT/('pilot' if pilot else 'fit')
    def tensors(key):
        return [torch.from_numpy(np.load(root/(key+'-'+k+'.npy'),mmap_mode='c')) for k in ('x','y')]
    a,b = tensors('train')
    x,y = tensors('cal')
    head = RoadHead().to(memory_format=torch.channels_last)
    optim = torch.optim.AdamW(head.parameters(),lr=.0025)
    def loss(x,y):
        pred = head(x.float().to(memory_format=torch.channels_last))
        target = y.float()/255.
        l = F.binary_cross_entropy_with_logits(pred,target,reduction='none')
        return (l*(1+6*target)).mean()
    best = float('inf')
    history = []
    for epoch in range(1,2 if pilot else 9):
        head.train()
        values = []
        for ids in torch.randperm(len(a)).split(48):
            optim.zero_grad(set_to_none=True)
            obj = loss(a[ids],b[ids])
            obj.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),2.)
            optim.step()
            values.append(obj.item())
        head.eval()
        with torch.no_grad():
            err = np.mean([loss(x[i:i+48],y[i:i+48]).item() for i in range(0,len(x),48)])
        row = dict(epoch=epoch,train=float(np.mean(values)),validation=float(err))
        print(row,flush=True)
        history.append(row)
        if err < best:
            best = err
            torch.save(dict(model=head.state_dict(),epoch=epoch,base=BASE_SHA),root/'best.pt')
        if epoch==5:
            optim.param_groups[0]['lr']=.0008
        (root/'history.json').write_text(json.dumps(history))


if __name__=='__main__':
    small = 'pilot' in sys.argv
    if 'fit-only' not in sys.argv:
        prepare(small)
    fit(small)
