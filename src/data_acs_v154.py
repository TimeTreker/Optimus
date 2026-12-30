"""Paired independent physical rollouts and chronological sensor reads."""
from pathlib import Path
import numpy as np
import torch

from acs_native_data import read, times_of, targets, DEADLINE
from acs_native_stream import Clip, EventInput, Readout, Write, move, outside_vehicle, native, RIG
from metis_town15_live import NativeDrive
from route_acs_v153 import road_packet
from sparse_nav import SDRouteProgress

OUT = Path('/out54')
WEB = OUT/'web'
OLD = Path('/out53')


class Capture(Clip):
    def __init__(self, site, mode, variant, *, root=OUT):
        folder = root/mode/(site['tag']+'-'+variant)
        rec = read(folder/'record.json')
        self.stats = s = rec['stats']
        assert s['split']==site['split'] and s['variant']==variant and s['mode']==mode
        self.laser_only = mode=='laser'
        NativeDrive.camera_parameters(self,rec['calibration'])
        rows = rec['rows']
        self.e = dict(tag=mode+'-'+s['id'],folder=str(folder))
        self.files = [r['files'] for r in rows]
        self.latest = {}
        self.hidden = set()
        self.steps = []
        times = times_of(rows)
        self.labels,self.valid = targets(rows,times)
        sd = SDRouteProgress(site['trip']['sd_route'])
        sources = (4,) if self.laser_only else range(5)
        for i,(r,stamp) in enumerate(zip(rows,times)):
            t = int(stamp)
            gnss = r['gnss']
            sd.observe(gnss['latitude'],gnss['longitude'])
            road = road_packet(sd,r,False)
            speed = r['vehicle']['speed_mps']
            omega = -r['imu']['gyro_radps'][2]
            ax,ay = r['imu']['accelerometer_mps2'][:2]
            dt = (t-times[i-1])*1e-6 if i else 0.
            assert not i or 0<dt<=.15
            pose = move(pose,.5*(speed+prev),omega,dt) if i else (0.,0.,0.)
            ds = (speed-prev)/dt if i else 0.
            prev = speed
            items = tuple(EventInput(k,i,t,pose,True) for k in sources)
            write = Write(t,i+1,t,pose,items)
            origin = move(pose,speed,omega,DEADLINE*1e-6)
            f = Readout(i,r['frame'],t,t+DEADLINE,origin,(speed/12.,omega),(),
                        [write],not i,tuple(k in sources for k in range(5)))
            f.motion = (float(np.clip(ds,-12,12))/6,float(i>0),ax/6,-ay/6)
            f.road = road
            self.steps.append(f)

    def packet(self,i):
        if not self.laser_only:
            return super().packet(i)
        raw = outside_vehicle(np.load(Path(self.e['folder'])/self.files[i]['lidar'])).copy()
        raw[:,:3] += np.asarray(RIG['lidar']['mount']['xyz_m'],'f4')
        _,x,cells = native(raw)
        return dict(points=x,cell=cells)


def clips(mode,split=None,complete=True):
    for site in read(OUT/'corridors.json'):
        if split and site['split']!=split:
            continue
        for variant in ('launch','recover'):
            p = OUT/mode/(site['tag']+'-'+variant)/'record.json'
            if not complete and not p.exists():
                continue
            if read(p)['stats']['valid']:
                yield Capture(site,mode,variant)


def burst(clip,k,n):
    raw,_,y,v,*_ = clip.window(k,k+n,False)
    for f in raw[0]:
        f.goal = ()
    return raw,y,v
