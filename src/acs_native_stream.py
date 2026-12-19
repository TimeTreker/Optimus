"""Strict student/label split, odometry-only transforms and event replay."""
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
import math
import json

import cv2
import numpy as np
import torch
from acs_clock import Event, queue, replay
from acs_native_data import (VIEWS, SOURCES, DEADLINE, TICKS, load, digest, times_of,
                              intent, targets, read)
from train_acs_native_points import native, outside_vehicle, project

RIG=read('/rig.json')['sensor_rig']
H,W=200,100
N=H*W
TTL=(1000000,)*4+(1200000,)


def relative(a,b):
    """Pose of b in a. Internal y is left."""
    c,s=math.cos(a[2]),math.sin(a[2])
    dx,dy=b[0]-a[0],b[1]-a[1]
    return (c*dx+s*dy,-s*dx+c*dy,b[2]-a[2])


def move(p,v,w,dt):
    a=p[2]+w*dt/2
    return (p[0]+v*dt*math.cos(a),p[1]+v*dt*math.sin(a),p[2]+w*dt)


def frames_for(tag,times,reset,seed,mode,hold,drop):
    # Generate transport independently of the student mask. Remove raw
    # events before running the student scheduler. No artificial frame copies.
    rng=np.random.default_rng(seed)
    events=[]
    hidden=set()
    for i,t in enumerate(times):
        for m in range(5):
            rx=int(t)+int(rng.integers(1000,4001))
            ready=rx+int(rng.integers(12000,55001))
            if rng.random()<.06:
                ready=rx+100000
            if mode=='ideal':
                rx=ready=int(t)
            e=Event(tag,m,i,int(t),rx,ready)
            if m==hold or (drop and i%23 in (6,7,8) and m==(i//23+seed)%5):
                hidden.add((i,m))
            events.append(e)
    def emitted(events):
        specs={'ideal':dict(merge=0,write=0),'sync':dict(period=100000,phase=int(times[0])+65000),'async':{}}
        versions,stats=queue(tag,events,**specs[mode])
        frames,more=replay(times,versions,reset,lag=DEADLINE)
        return frames,stats+more
    whole,_=emitted(events)
    student,counts=emitted([e for e in events if (e.frame,e.source) not in hidden])
    counts['hidden']=len(hidden)
    accepted=sum(len(v.events) for f in student for _,v in f.writes)
    assert accepted+sum(n for k,n in counts.items() if k!='delayed')==len(events)
    return student,whole,hidden,counts


@dataclass
class EventInput:
    source:int
    index:int
    cap:int
    pose:tuple
    depth:bool


@dataclass
class Write:
    cutoff:int
    version:int
    published:int
    pose:tuple
    items:tuple


@dataclass
class Readout:
    index:int
    frame:int
    cap:int
    deadline:int
    pose:tuple
    ego:tuple
    goal:tuple
    writes:list
    reset:bool
    live:tuple


class Clip:
    def __init__(self,e,epoch,*,mode='async',hold=None,drop=None):
        rows,metadata=load(e)
        assert digest((Path(e['folder'])/'manifest.json').read_bytes())==e['sha_meta']
        self.e=e
        self.files=[r['files'] for r in rows]
        self.times=times_of(rows)
        self.labels,self.valid=targets(rows,self.times)
        seed=(int(e['sha'][:8],16)+epoch*10007)&0xffffffff
        train=e['name']!='dev'
        self.hold=hold if hold is not None else (seed%4 if train and seed%3==0 else -1)
        gaps=set((np.flatnonzero(np.diff(self.times)>350000)+1).tolist())
        self.resets=gaps|{0}
        frames,teacher,self.hidden,self.counts=frames_for(e['tag'],self.times,gaps,seed,mode,
                                    self.hold,train if drop is None else drop)
        self.teacher=[f.now for f in teacher]
        self.steps=[]
        self.capture=[]
        goals=intent(metadata,rows)
        sequence=0
        known_laser=set()
        speeds=[r['vehicle']['speed_mps'] for r in rows]
        angular=[-r['imu']['gyro_radps'][2] for r in rows]
        for i,(f,t) in enumerate(zip(frames,self.times)):
            if i in self.resets:
                known_laser.clear()
                p=(0.,0.,0.)
            else:
                p=move(p,(speeds[i]+speeds[i-1])*.5,angular[i],(t-self.times[i-1])*1.e-6)
            self.capture.append(p)
            writes=[]
            for ref,v in f.writes:
                # Current velocity is available only from the last capture at cutoff.
                at=move(self.capture[ref],speeds[ref],angular[ref],(v.cutoff-self.times[ref])*1.e-6)
                known_laser.update(a.frame for a in v.events if a.source==4)
                items=tuple(EventInput(a.source,a.frame,a.cap,self.capture[a.frame],
                                       a.frame in known_laser) for a in v.events)
                sequence+=1
                writes.append(Write(v.cutoff,sequence,v.published,at,items))
            origin=move(p,speeds[i],angular[i],DEADLINE*1.e-6)
            self.steps.append(Readout(i,rows[i]['frame'],int(t),int(f.deadline),origin,
                              (speeds[i]/12.,angular[i]),tuple(goals[i]),writes,i in self.resets,f.now))
        assert len(self.steps)==e['n']
        self.latest={}

    def packet(self,i):
        if i in self.latest:
            return self.latest[i]
        folder=Path(self.e['folder'])
        paths=self.files[i]
        cams=[]
        for view in VIEWS:
            bgr=cv2.imread(str(folder/paths[view]))
            assert bgr is not None and bgr.shape==(270,480,3)
            cams.append(bgr[:,:,::-1])
        raw=outside_vehicle(np.load(folder/paths['lidar'],allow_pickle=False)).copy()
        raw[:,:3]+=np.asarray(RIG['lidar']['mount']['xyz_m'],'f4')
        assert np.isfinite(raw).all()
        visible,xy,depths=[],[],[]
        for k in VIEWS:
            camera=RIG[k]
            u,v,z=(a[0] for a in project(raw[:,:3],camera,[camera['mount']['yaw_deg']]))
            gx,gy=2*(u+.5)/480-1,2*((v+.5)*504/270+4)/512-1
            ok=(z>.5)&(abs(gx)<=1-1/56)&(abs(gy)<=1-1/32)
            cell=(v//4).astype(int)*120+(u//4).astype(int)
            depth=np.full(68*120,256.,'f4')
            np.minimum.at(depth,cell[ok],z[ok])
            ok[ok]=z[ok]<=depth[cell[ok]]+.25
            visible.append(ok*(1-.5*abs(gx)))
            xy.append(np.stack((gx,gy),-1))
            depths.append(depth.reshape(68,120))
        keep,x,cells=native(raw)
        return dict(rgb=torch.from_numpy(np.stack(cams)),points=x,cell=cells,
                    quality=torch.from_numpy(np.stack(visible)[:,keep]),
                    grid=torch.from_numpy(np.stack(xy)[:,keep]),
                    depth=torch.from_numpy(np.stack(depths)))

    def window(self,start,end,learn):
        steps=self.steps[start:end]
        req={(e.index,e.source) for f in steps for v in f.writes for e in v.items}
        keys=sorted(req)
        need=sorted(set(range(start,end))|{i for i,m in keys})
        records={i:self.packet(i) for i in need}
        self.latest={i:r for i,r in records.items() if i>=end-3}
        assert not (req & self.hidden)
        # Only transmitted events can enter the student encoder, including
        # packets that were captured in the preceding truncated window.
        cams={(i,m):records[i]['rgb'][m] for i,m in keys if m<4}
        scans={i:(records[i]['points'],records[i]['cell']) for i,m in keys if m==4}
        depth={i:records[i]['depth'] for i in need if any(
            a.index==i and a.source<4 and a.depth for f in steps for v in f.writes for a in v.items)}
        labels=None
        if learn:
            pairs={}
            teachers={}
            for f in steps:
                i=f.index
                r=records[i]
                ok=self.teacher[i]
                if not (f.live[4] and ok[4]):
                    continue
                for m in range(4):
                    if ok[m]:
                        teachers[i,m]=r['rgb'][m]
                pairs[i]=(r['quality']*torch.tensor(ok[:4])[:,None],r['grid'])
            labels=(teachers,pairs)
        return (steps,cams,scans,depth),labels,torch.from_numpy(self.labels[start:end]),torch.from_numpy(self.valid[start:end])

    def batches(self,offset=0,n=10,learn=True):
        while offset<len(self.steps):
            end=min(offset+n,len(self.steps))
            end=min([end]+[i for i in self.resets if offset<i<end])
            yield offset,end,self.window(offset,end,learn)
            offset=end
