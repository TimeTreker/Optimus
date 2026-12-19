"""Bounded, ordered ACS training stream. No teacher data in the student input."""
import io
import pickle
import shutil

import numpy as np
import torch
from torch.nn import functional as F

from acs_points import ROOT, cloud_xyz, pillars, targets
from metis_joint_data import Sensors
from metis_joint_stream import Prefetch, StreamClip, stage, BUDGET


MAX_GAP_US = 350000


def timestamps(rows):
    return np.array([round(r['sim_time_s']*1e6) for r in rows],dtype='i8')


def boundaries(times):
    dt = np.diff(times)
    assert (dt>0).all()
    return (np.flatnonzero(dt>MAX_GAP_US)+1).tolist()


class ACSClip(StreamClip):
    def __init__(self,*args):
        super().__init__(*args)
        self.times = timestamps(self.rows)
        self.reset = boundaries(self.times)
        for i in self.reset:
            self.prev[i:] = np.maximum(self.prev[i:],i)

    def decode(self, blobs):
        # Both the student and frozen teacher use exactly the same original bytes.
        pc = cloud_xyz(np.load(io.BytesIO(blobs[-1]), allow_pickle=False))
        return super().decode(blobs), pc

    def read_frames(self, frames):
        parts = super().read_frames(frames)
        previous = getattr(self, 'clouds', {})
        self.clouds = {i:previous[i] if i in self.recent else item[1] for i,item in parts.items()}
        return {i:item if i in self.recent else item[0] for i,item in parts.items()}


def raw_inputs(clip, a, b, x):
    clouds = [clip.clouds[i] for i in range(a,b)]
    points = [pillars(pc) for pc in clouds]
    data = np.concatenate([p[1] for p in points])
    cell = np.concatenate([p[2]+1024*i for i,p in enumerate(points)])
    reset = a==0 or a in clip.reset
    dt = np.diff(clip.times[a:b],prepend=clip.times[a if reset else a-1])
    assert np.all(dt<=MAX_GAP_US) and (dt[1:]>0).all()
    if reset:
        x['step'][0].zero_()
    x.update(points=torch.from_numpy(data),cell=torch.from_numpy(cell),interval_us=torch.from_numpy(dt))
    return clouds


def correspondences(clouds):
    # Sample all 4*B feature maps in one operation, preserving camera and point order.
    parts = []
    offset = 0
    for pc in clouds:
        ids,views,grid,w,n = targets(pc)
        for j in range(4):
            select = views==j
            parts.append((ids[select]+offset,grid[select],w[select]))
        offset += n
    limit = max(1,max(len(ids) for ids,_,_ in parts))
    padded = np.zeros((len(parts),1,limit,2),'f4')
    take = []
    for i,(ids,coords,_) in enumerate(parts):
        padded[i,0,:len(ids)] = coords
        take.append(i*limit+np.arange(len(ids),dtype='i8'))
    return dict(index=torch.from_numpy(np.concatenate([p[0] for p in parts])),
                weight=torch.from_numpy(np.concatenate([p[2] for p in parts])),
                grid=torch.from_numpy(padded),take=torch.from_numpy(np.concatenate(take)))


@torch.no_grad()
def values(teacher,x,match):
    # Only current frames, in capture order. No lookahead or padded previous frames.
    images = x['rgb'][x['back'][:,1]].flatten(0,1).float()/255
    small = F.interpolate(images,(216,384),mode='bilinear',align_corners=False,antialias=True)
    _,spatial = teacher(small,return_semantics=True)
    assert not teacher.training and not spatial.requires_grad
    samples = F.grid_sample(spatial.float(),match['grid'],align_corners=False)
    f = samples.permute(0,2,3,1).reshape(-1,384)[match['take']]
    return F.normalize(f,dim=1).half()


def cached(path,key,n):
    if not path.is_file():
        return None
    try:
        item = torch.load(path,map_location='cpu',weights_only=True)
        if item['key']!=key or item['points']!=n:
            return None
        a,w,v = (item[k] for k in ('index','weight','value'))
        if (a.shape!=w.shape or v.shape!=(len(a),384) or a.dtype!=torch.long
                or not ((a>=0)&(a<n)).all() or not torch.isfinite(v).all()
                or not torch.isfinite(w).all()):
            return None
        return dict(index=a,weight=w,value=v)
    except (OSError,RuntimeError,EOFError,KeyError,ValueError,pickle.UnpicklingError):
        return None


def save_target(path,key,n,target):
    # Cache one compact target per unique window. No epoch-specific copies.
    if shutil.disk_usage(path.parent).free < BUDGET:
        return
    tmp = path.with_suffix('.part')
    try:
        cpu = {k:t.detach().cpu() for k,t in target.items()}
        torch.save(dict(cpu,key=key,points=n),tmp)
        tmp.replace(path)
    except (OSError,RuntimeError) as exc:
        print('teacher cache skipped',exc,flush=True)
        tmp.unlink(missing_ok=True)


class TrainingStream(Prefetch):
    def sequence(self,entries,size,offset=0,*,sample=False):
        for i,e in enumerate(entries):
            clip = ACSClip(e,self.sensors,self.pool,self.cache)
            a,b = (clip.size//2-16,clip.size//2+16) if sample else (offset if not i else 0,clip.size)
            for end in [i for i in clip.reset if a<i<b]+[b]:
                yield from self.batches(clip,a,end,size)
                a = end

    def prepare(self,iterator):
        item = next(iterator,None)
        if item is None:
            return
        clip,a,b = item
        x,y = clip.batch(a,b,'cpu')
        clouds = raw_inputs(clip,a,b,x)
        match = {}
        if clip.name!='dev':
            assert clip.name in ('scale','expert')
            key,path = self.sensors.identity(clip,a,b)
            match = cached(path,key,len(x['points']))
            if match is None:
                match = correspondences(clouds)
        # Prefetch pinning is done by the producer. The teacher stays separate.
        x,y,match = stage((x,y,match),self.device=='cuda')
        y.update({'cl_'+k:t for k,t in match.items()})
        return clip,a,b,(x,y)


class FullSensors(Sensors):
    def __init__(self,teacher,digest,root=ROOT):
        super().__init__()
        self.teacher = teacher.requires_grad_(False).eval()
        self.digest = digest
        self.cache = root/'frozen-points-v1'
        self.cache.mkdir(exist_ok=True)
        self.raw_cache = root/'sensor-blobs-v1'

    def identity(self,clip,a,b):
        key = f'{self.digest}-{clip.e["sha"]}-{a}-{b}'
        return key,self.cache/(key+'.pt')

    def batch_stream(self,entries,device,size,offset=0,*,single_sample=False):
        with TrainingStream(self,device,self.raw_cache,workers=4,depth=5 if device=='cuda' else 2) as stream:
            todo = stream.sequence(entries,size,offset,sample=single_sample)
            for clip,a,b,x,y,wait in stream.read(todo):
                match = {k[3:]:y.pop(k) for k in tuple(y) if k.startswith('cl_')}
                if clip.name=='dev':
                    assert not match
                else:
                    if 'value' not in match:
                        match['value'] = values(self.teacher,x,match)
                        del match['grid'],match['take']
                        key,path = self.identity(clip,a,b)
                        save_target(path,key,len(x['points']),match)
                    y['teacher'] = dict(match,points=len(x['points']))
                yield clip,a,b,x,y,wait
