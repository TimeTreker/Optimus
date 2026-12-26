"""METIS V1.5. Local corrections and road descriptors are read-only context."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import io

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import numpy as np

from acs_v14 import AllInputs, SOURCES, D, read_goal, mlp
from acs_v15_priors import F as ROAD_WIDTH, READ_US, FIELDS
from acs_staged import ROOT, WEB, read, digest, V14, setup as parent, student, NoTrajectory

VERSION='ACS-BEV-V1.5'
CONTROL=Path('/control')
FIXED=CONTROL/'group-weights/epoch-001/group-001.pt'
assert V14 and (ROOT/'experiment').read_text().strip()==VERSION


@dataclass(frozen=True)
class Packet:
    source: int
    cap: int
    quality: torch.Tensor
    road: torch.Tensor
    sigma: tuple


@lru_cache(None)
def inputs():
    c=read(ROOT/'catalog.json')
    cfg=read(ROOT/'calibration.json')
    index=read(WEB/'groups-10k.json')
    assert c['manifest']==cfg['manifest']==index['manifest']
    assert cfg['training']==index['groups'][0]['tags']
    assert cfg['code']==digest(Path('calibrate_acs_v15.py').read_bytes())
    assert c['fields']==FIELDS and c['code']==digest(Path('acs_v15_priors.py').read_bytes())
    return c['items'],np.asarray(cfg['scale'])


@lru_cache(6)
def cached(tag,sha):
    row,scale=inputs()
    data=(ROOT/'packets'/(tag+'.npz')).read_bytes()
    assert row[tag]['sha']==sha and row[tag]['packet']==digest(data)
    with np.load(io.BytesIO(data),allow_pickle=False) as z:
        assert set(z.files)=={'cap','frame','source','origin','cov','road','quality'}
        frame,cap,src,origin,road,info=(z[k] for k in ('frame','cap','source','origin','road','quality'))
        cov=z['cov']*scale[None,:,None]*scale[None,None,:]
    out=[]
    for j,(cur,stamp) in enumerate(zip(frame,cap)):
        if src[j]<0:
            assert origin[j]<0 and not road[j].any()
            out.append(None)
            continue
        assert j>0 and src[j]==frame[j-1]<cur and origin[j]==cap[j-1]<stamp
        assert 0<stamp-origin[j]<=350000
        sigma=np.sqrt(cov[j].diagonal())
        corr=cov[j]/np.outer(sigma,sigma)
        assert np.isfinite(corr).all() and np.linalg.eigvalsh(cov[j]).min()>0
        quality=np.stack([info[j],np.r_[sigma[:2],sigma[2]*100,corr[0,1],corr[0,2],corr[1,2]],
                          np.r_[np.log(sigma),info[j,4],info[j,5],1.]])
        out.append(Packet(int(src[j]),int(origin[j]),torch.tensor(quality,dtype=torch.float32),
                          torch.from_numpy(road[j]),tuple(map(float,sigma))))
    return frame,cap,out


def attach(e,raw):
    frame,cap,data=cached(e['tag'],e['sha'])
    for f in raw[0]:
        i=f.index
        if frame[i]!=f.frame or cap[i]!=f.cap or f.deadline!=f.cap+READ_US:
            raise ValueError('misaligned prior')
        packet=data[i]
        if f.reset and packet is not None:
            raise ValueError('prior crosses recording boundary')
        f.local_prior=packet
    return raw


class Shared15(AllInputs):
    def __init__(self):
        super().__init__()
        self.register_buffer('ids',torch.tensor([i for i in range(6) for _ in range(4)]
                           +[6,7,8,9]+[10]*3+[11]*32+[12]),persistent=False)
        self.pose_encoder=mlp(6,64,D)
        self.pose_type=nn.Parameter(torch.randn(3,D)*.02)
        self.map_encoder=mlp(ROAD_WIDTH+2,96,D)
        x,y=torch.meshgrid(torch.arange(8),torch.arange(4),indexing='ij')
        xy=torch.stack(((x*10-15)/60,(y*10-15)/20),-1).reshape(32,2)
        self.register_buffer('centers',xy,persistent=False)

    def packet(self,f,before,writer,bank,prior):
        if prior is not None:
            raise ValueError('ambiguous legacy prior')
        parts=super().packet(f,before,writer,bank,None)
        p=f.local_prior
        if p is not None:
            if f.reset or not p.source<f.frame or not 0<f.cap-p.cap<=350000:
                raise ValueError('invalid prior clock')
            q,r=p.quality,p.road
        else:
            q=torch.zeros(3,6)
            r=torch.zeros(32,ROAD_WIDTH)
        return (*parts[:7],q,r)

    def forward(self,x,pos,ages,packets,ego):
        vals,cover,meta,hist,support,nums,flags,q,m=map(torch.stack,zip(*packets))
        q=q.to(x.device,non_blocking=True)
        m=m.to(x.device,non_blocking=True)
        b=len(x)
        rig=self.rig[None].expand(b,-1,-1)
        meta=torch.cat((meta,rig),-1).repeat_interleave(4,1)
        sensor=self.sensor(vals)+self.meta(torch.cat((meta,cover[...,None]),-1))
        observed=torch.cat((sensor,self.memory(hist)),1)+self.patch.repeat(6,1)
        goal=read_goal(nums[:,3],ego)
        local=self.numeric(torch.cat((nums[:,:3],goal[:,None]),1))
        pose=self.pose_encoder(q)+self.pose_type
        sd=self.map_encoder(torch.cat((self.centers[None].expand(b,-1,-1),m),2))
        content=torch.cat((observed,local,pose,sd,x.new_zeros(b,1,D)),1)
        tokens=self.norm(content+self.kind(self.ids))
        valid=torch.cat((cover>0,support>0,flags[:,:4]>0,(q[:,2:,5]>0).expand(b,3),
                         m.ne(0).any(-1),flags[:,-1:]>0),1)
        for name in self.disabled:
            if name not in ('pose_sigma','sd_route'):
                raise ValueError('unsupported ablation')
            valid=valid & (self.ids!=SOURCES.index(name))
        geometry=torch.cat((pos[None].expand(b,-1,-1),ages),-1)
        gates=[]
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                x,g=checkpoint(block,x,geometry,tokens,valid,use_reentrant=False)
            else:
                x,g=block(x,geometry,tokens,valid)
            gates.append(g)
        bins=F.one_hot(self.ids,len(SOURCES)).float()
        counts=valid.float()@bins
        gates=(torch.stack(gates).float()@bins)/counts.clamp_min(1.)
        return x,gates,counts


def extend(net,device):
    # Preserve the exact V1.4 initial state wherever names overlap.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(151701)
        fusion=Shared15()
    missing,extra=fusion.load_state_dict(net.fusion.state_dict(),strict=False)
    assert not extra and missing and all(k.startswith(('pose_encoder.','pose_type','map_encoder.')) for k in missing)
    net.fusion=fusion.to(device).train(net.training)
    return net


def setup(device):
    net,teacher,points=parent(device,1)
    return extend(net,device),teacher,points


def load_model(path,new,device='cpu'):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    net=student()
    net.planner=NoTrajectory()
    if new:
        if ck['progress']['arch']!=VERSION:
            raise ValueError('unexpected architecture')
        extend(net,'cpu')
    net.load_state_dict(ck['model'],strict=True)
    net.writer.fast=device=='cuda'
    row=ck['progress'] if 'progress' in ck else ck['training']
    return net.to(device).eval(),int(row['steps']),int(row['trained'])


def fixed():
    ck=torch.load(FIXED,map_location='cpu',weights_only=True)
    ix=read(WEB/'groups-10k.json')
    row=ck['training']
    assert row['frames']==row['trained']==10000 and row['epoch']==row['group']==row['stage']==1
    assert ck['manifest']==ix['manifest'] and ck['tags']==ix['groups'][0]['tags']
    return row
