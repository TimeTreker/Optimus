"""Causal replay at sensor deadlines. Shared by the full trainer and label-free inference."""
from functools import lru_cache
import cv2
import numpy as np
import torch

from acs_clock import schedule
from acs_full_stream import FullSensors, TrainingStream, raw_inputs, values, timestamps
from acs_points import pillars, read_cloud, targets
from bev_policy import CAMERAS, relative_pose
from metis_horizon_raster import HorizonRaster
from metis_joint_data import RIG
from metis_joint_stream import stage
from native_raster import Raster


@lru_cache(maxsize=1)
def owners():
    # A pooled 4x4 block may contain two cameras. Suppress the whole RGB part if
    # an unavailable view could influence even one of its mean / max channels.
    native=Raster(RIG,256)
    own=torch.from_numpy(native.pixel//(480*270)).long()
    wide=HorizonRaster(RIG).view
    seen=np.stack([(wide==k).reshape(87,4,64,4).any(axis=(1,3)) for k in range(4)])
    return own,torch.from_numpy(seen)


def restrict(x,live):
    """Remove unavailable bytes on all baseline branches before the first encoder."""
    assert live.device.type=='cpu'
    own,views=owners()
    x['rgb']=x['rgb']*live[:,:4,None,None,None]
    x['native'][...,:3]*=live[:,own].unsqueeze(-1)
    x['native'][...,3:]*=live[:,4,None,None,None]
    hide=((~live[:,:4,None,None])&views[None]).any(1)|(~views.any(0))
    x['wide'][...,:4]*=(~hide).unsqueeze(-1)
    x['wide'][...,4:]*=live[:,4,None,None,None]
    for k in ('lidar','returns'):
        x[k]*=live[:,4].reshape(-1,*([1]*(x[k].ndim-1)))
    keep=live[x['back'][:,1],4][x['cell']//1024]
    x['points'],x['cell']=x['points'][keep],x['cell'][keep]
    x['available']=live[x['back'][:,1]]


def window(clip,a,b,mode):
    if not hasattr(clip,'times'):
        clip.times=timestamps(clip.rows)
    frames,_=schedule(clip,mode)
    late=[]
    plan=[]
    for i in range(a,b):
        f=frames[i]
        prev=frames[i-1].deadline if i and i not in clip.reset else int(clip.times[i])
        batches=[]
        for ref,v in f.writes:
            # During a 200/300 ms gap the latest available odometry is i-1.
            assert ref in (i-1,i) and prev<=v.cutoff<=v.published<=f.deadline
            rows=[]
            for e in v.events:
                j=-1
                if e.frame<i:
                    j=len(late)
                    late.append((e,ref))
                rows.append((e.source,v.cutoff-e.cap,j))
            batches.append((v.cutoff,v.published,tuple(rows)))
        plan.append((prev,f.deadline,tuple(batches)))
    return frames,plan,late


def delayed_inputs(clip,events,x):
    # Late views use their own image tokens, calibration and capture pose.
    # Late LiDAR points are transformed to the current body's axes before pooling.
    rgb=[]; cameras=[]; pose=[]; points=[]; cell=[]
    for k,(e,i) in enumerate(events):
        row=clip.rows[e.frame]
        delta=relative_pose(row,clip.rows[i])
        if e.source<4:
            image=cv2.imread(str(clip.folder/row['files'][CAMERAS[e.source]]))
            rgb.append(image[:,:,::-1].transpose(2,0,1))
            cameras.append(e.source)
            pose.append(delta)
        else:
            pc=read_cloud(clip,e.frame)
            c,s=np.cos(delta[2]),np.sin(delta[2])
            pc[:,:2]=(pc[:,:2]-delta[:2])@np.array([[c,-s],[s,c]],'f4')
            _,p,idx=pillars(pc)
            points.append(p)
            cell.append(idx+1024*k)
    if rgb:
        x.update(late_images=torch.from_numpy(np.stack(rgb)),late_cameras=torch.tensor(cameras),
                 late_motion=torch.from_numpy(np.stack(pose)))
    if points:
        x.update(late_points=torch.from_numpy(np.concatenate(points)),late_cell=torch.from_numpy(np.concatenate(cell)))


def bind(clip,a,b,x,mode):
    frames,plan,late=window(clip,a,b,mode)
    ids=np.unique(np.stack((clip.prev[a:b],np.arange(a,b)),1))
    live=torch.tensor([frames[int(j)].now for j in ids],dtype=torch.bool)
    assert len(live)==len(x['rgb'])
    restrict(x,live)
    delayed_inputs(clip,late,x)
    return plan


def projection_targets(clouds,available,hidden):
    # Rows are point-level CL, single-surface MV, or missing-camera recovery.
    # Match only current published point clouds and camera observations.
    chunks=[]
    offset=0
    for i,(pc,live) in enumerate(zip(clouds,available)):
        if not live[4]:
            continue
        ids,_,cell=pillars(pc)
        quality,grid=targets(pc,all_views=True)
        quality*=live[None,:4]
        cam=quality.argmax(1)
        q=quality[np.arange(len(cam)),cam]
        cl=np.flatnonzero(q>0)
        if len(cl)>512:
            cl=cl[np.linspace(0,len(cl)-1,512,dtype=int)]
        # Exclude mixed-height pillars and keep one trusted surface per cell.
        z=pc[ids,2]
        lo=np.full(1024,np.inf)
        hi=-lo.copy()
        np.minimum.at(lo,cell,z)
        np.maximum.at(hi,cell,z)
        valid=(quality[:,hidden]>0)&((hi[cell]-lo[cell])<.28)
        pair=((quality>0).sum(1)>1)
        ranked=np.flatnonzero(valid)
        ranked=ranked[np.argsort(-(pair[ranked].astype('f4')+quality[ranked,hidden]),kind='stable')]
        picks=ranked[np.unique(cell[ranked],return_index=True)[1]]
        for view in range(4):
            for kind,idx in ((0,cl[cam[cl]==view]),(1,picks[pair[picks]]),(2,picks[~pair[picks]])):
                if not len(idx) or (kind and view!=hidden):
                    continue
                index=idx+offset if kind==0 else cell[idx]+i*1024
                chunks.append((4*i+view,index,kind,grid[idx,view],quality[idx,view]))
        offset+=len(ids)
    n=4*len(clouds)
    lengths=np.zeros(n,dtype='i8')
    for j,ids,*_ in chunks:
        lengths[j]+=len(ids)
    width=max(1,int(lengths.max()))
    coords=np.zeros((n,1,width,2),'f4')
    pos=np.zeros(n,dtype='i8')
    idx=[]; kind=[]; weights=[]; take=[]
    for j,ids,k,g,w in chunks:
        s=pos[j]
        pos[j]+=len(ids)
        coords[j,0,s:pos[j]]=g
        idx.extend(ids)
        kind.extend([k]*len(ids))
        weights.extend(w)
        take.extend(j*width+np.arange(s,pos[j]))
    return dict(grid=torch.from_numpy(coords),take=torch.tensor(take,dtype=torch.long),
                index=torch.tensor(idx,dtype=torch.long),kind=torch.tensor(kind,dtype=torch.long),
                weight=torch.tensor(weights,dtype=torch.float32))


def held_view(clip,a):
    return (int(clip.e['sha'][:8],16)+a//8)%4


class ReplayStream(TrainingStream):
    def prepare(self,iterator):
        item=next(iterator,None)
        if item is None:
            return
        clip,a,b=item
        x,y=clip.batch(a,b,'cpu')
        clouds=raw_inputs(clip,a,b,x)
        bind(clip,a,b,x,self.sensors.mode)
        if clip.name!='dev':
            assert clip.name in ('scale','expert')
            match=projection_targets(clouds,x['available'].numpy(),held_view(clip,a))
            y.update({'rep_'+k:t for k,t in match.items()})
        return clip,a,b,stage((x,y),self.device=='cuda')


class ReplaySensors(FullSensors):
    mode='async'

    def batch_stream(self,entries,device,size,offset=0,*,single_sample=False):
        with ReplayStream(self,device,self.raw_cache,workers=3,depth=3 if device=='cuda' else 2) as stream:
            order=stream.sequence(entries,size,offset,sample=single_sample)
            for clip,a,b,x,y,wait in stream.read(order):
                _,x['plan'],_=window(clip,a,b,self.mode)
                if clip.name!='dev':
                    h=held_view(clip,a)
                    x['held']=h
                    match={k[4:]:y.pop(k) for k in tuple(y) if k.startswith('rep_')}
                    # Teacher and student share availability. Only the auxiliary
                    # leave-one-out student is forbidden to see this target camera.
                    t=values(self.teacher,x,match)
                    for j,name in enumerate(('teacher','mv','mask')):
                        use=match['kind']==j
                        y[name]=dict(index=match['index'][use],value=t[use],weight=match['weight'][use])
                    y['teacher']['points']=len(x['points'])
                yield clip,a,b,x,y,wait
