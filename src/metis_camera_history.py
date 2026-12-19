"""Check whether a current ground point could have been projected into earlier cameras.

Geometry only. This does not establish visibility, correspondence, or inference quality.
"""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from bev_policy import CAMERAS, camera_projection, plane, relative_pose
from metis_joint_data import RIG, splits
from town15_scene_targets import sensor_motion
from town15_fit_cache import atomic_json

SIZE=256


def parameters():
    params=[]
    for name in CAMERAS:
        cam=RIG[name]
        m=cam['mount']
        optics=cam['attributes']
        assert m.get('roll_deg',0.)==0
        yaw,pitch=(math.radians(m[k+'_deg']) for k in ('yaw','pitch'))
        width=math.tan(math.radians(float(optics['fov']))/2)
        height=width*float(optics['image_size_y'])/float(optics['image_size_x'])
        params.append((*m['xyz_m'],math.cos(yaw),math.sin(yaw),math.cos(pitch),math.sin(pitch),width,height))
    return params


def project(params,x,y):
    bits=np.zeros(x.shape,'u1')
    for j,(a,b,h,cy,sy,cp,sp,w,v) in enumerate(params):
        along=(x-a)*cy+(y-b)*sy
        z=along*cp-h*sp
        ok=(z>.5)&(np.abs((y-b)*cy-(x-a)*sy)<z*w)&(np.abs(along*sp+h*cp)<z*v)
        bits|=ok.astype('u1')<<j
    return bits


def measure(motions):
    params=parameters()
    xx,yy=(v.numpy().flatten() for v in plane(SIZE))
    current=project(params,xx,yy)
    _,mask=camera_projection(RIG,SIZE,height_m=0.)
    assert np.array_equal(current,(mask*(2**torch.arange(4))[:,None,None]).sum(0).flatten().numpy())
    single=(current!=0)&((current&(current-1))==0)
    assert single.sum()==56632
    # Match the coverage display, including cells beneath the vehicle.
    empty=(current==0)
    near=(xx*xx+yy*yy<64)
    groups={'core':np.ones_like(single),'near':near}
    results={k:Counter() for k in groups}
    distances=[]
    for first in range(0,len(motions),16):
        m=np.array(motions[first:first+16],dtype='f4')
        dx,dy,t=m[:,:,None].transpose(1,0,2)
        distances.extend(np.hypot(dx,dy).flatten().tolist())
        # Pose of the current ego expressed in the earlier ego frame.
        x=dx+np.cos(t)*xx-np.sin(t)*yy
        y=dy+np.sin(t)*xx+np.cos(t)*yy
        old=project(params,x,y)
        same=(old&current)!=0
        other=(old&~current)!=0
        for name,g in groups.items():
            single_group=g&single
            missing=g&empty
            results[name].update(single=int(single_group.sum())*len(m),
                empty=int(missing.sum())*len(m),
                same=int((single_group&same).sum()),other=int((single_group&other).sum()),
                only_other=int((single_group&other&~same).sum()),
                past=int((missing&(old!=0)).sum()))
    for v in results.values():
        assert v['same']+v['only_other']<=v['single'] and v['only_other']<=v['other']
    return dict(pairs=len(motions),metres=float(np.mean(distances)),**results)


def main():
    torch.set_num_threads(1)
    offsets={1:[],5:[],10:[]}
    frames=0
    _,dev=splits()
    for e in dev:
        raw=(Path(e['folder'])/'samples.jsonl').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==e['sha']
        rows=[json.loads(line) for line in raw.splitlines()]
        sensor_motion(rows)
        frames+=len(rows)
        for i,now in enumerate(rows):
            if i<10:
                continue
            if any(abs(now['sim_time_s']-rows[i-n]['sim_time_s']-.1*n)>.025 for n in offsets):
                continue
            for n in offsets:
                offsets[n].append(relative_pose(now,rows[i-n]))
    assert frames==9598 and len({len(v) for v in offsets.values()})==1
    results=[]
    for n,motions in offsets.items():
        row=dict(seconds=n/10,**measure(motions))
        print(row,flush=True)
        results.append(row)
    atomic_json(Path('/joint/viewer/history-coverage.json'),dict(frames=frames,clips=len(dev),items=results))


if __name__=='__main__':
    main()
