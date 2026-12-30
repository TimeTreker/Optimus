"""Real, held-out RGB frames and model trajectories for diagnostic playback only."""
from pathlib import Path
import json
import shutil
import numpy as np
from route_acs_v153 import atomic

root=Path('/out55')
web=root/'web'
models=('v153','v154','v155')


def read(path):
    return json.loads(path.read_bytes())


def pack():
    clips={}
    records=read(web/'rgb.json')['records']
    for rec in records:
        if not rec['valid'] or rec['split']!='hold':
            continue
        tag=rec['id']
        folder=root/'rgb'/tag
        rows=read(folder/'record.json')['rows']
        with np.load(root/'offline'/('long-rgb-'+tag+'.npz')) as data:
            n=len(data['y'])
            assert n==126 and data['valid'].all()
            dest=web/'held'/tag
            dest.mkdir(parents=True,exist_ok=True)
            frames=[]
            for i,r in enumerate(rows[:n]):
                photo=folder/r['files']['front']
                assert photo.resolve().is_relative_to(folder)
                dst=dest/(str(i)+'.jpg')
                if not dst.exists():
                    shutil.copyfile(photo,dst)
                paths={k:data[k][i].round(5).tolist() for k in ('y',*models)}
                frames.append(dict(frame=r['frame'],speed=r['vehicle']['speed_mps'],at=r['sim_time_s']-rows[0]['sim_time_s'],paths=paths))
            parts={}
            for start,stop in ((0,n),(0,24),(60,n)):
                part={}
                for k in models:
                    diff=data[k][start:stop]-data['y'][start:stop]
                    err=np.linalg.norm(diff,axis=-1)
                    part[k]=dict(ade=float(err.mean()),bias=float(-diff[:,1,1].mean()),
                                 lat1=float(abs(diff[:,1,1]).mean()),forward1=float(diff[:,1,0].mean()),
                                 longitudinal=float(abs(diff[...,0]).mean()),lateral=float(abs(diff[...,1]).mean()))
                parts[f'{start}-{stop}']=part
            clips[tag]=dict(kind=rec['kind'],turn=rec['turn'],frames=frames,parts=parts)
    atomic(web/'held.json',clips)
    print('holdout',[(tag,len(c['frames'])) for tag,c in clips.items()])


if __name__=='__main__':
    pack()
