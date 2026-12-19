"""ACS-BEV V1.1 P1. Train a LiDAR point encoder with a frozen camera teacher."""
import json
import sys
import time
from pathlib import Path
from hashlib import sha256

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from bev_policy import CAMERAS
from dinov3_camera import DINOv3CameraEncoder, encoder_config
from lidar_camera_alignment import project
from town15_scene_targets import outside_vehicle

ROOT=Path('/p1')
MODEL=Path('/weights/model.safetensors')


class NativePoints(nn.Module):
    def __init__(self):
        super().__init__()
        self.point=nn.Sequential(nn.Linear(7,96),nn.LayerNorm(96),nn.SiLU(),
                                 nn.Linear(96,128),nn.LayerNorm(128),nn.SiLU())
        self.projection=nn.Linear(128,384)

    def forward(self,x):
        return self.projection(self.point(x))

    @torch.no_grad()
    def pillars(self,x,cells):
        # Diagnostic only. CL is computed on individual returns before pooling.
        v=self.point(x)
        field=v.new_zeros((20000,128))
        field.scatter_reduce_(0,cells[:,None].expand_as(v),v,'amax',include_self=False)
        return field.T.reshape(1,128,200,100),torch.bincount(cells,minlength=20000).reshape(200,100)>0


def native(xyzi):
    # Raw sensor and projection are right positive. The native BEV is left positive.
    p=xyzi.copy()
    p[:,1]*=-1
    pos=(p[:,:2].astype('f8')+20.)/.4
    i=np.floor(pos).astype(int)
    keep=np.flatnonzero(((i>=0)&(i<[200,100])).all(1))
    i=i[keep]
    p=p[keep]
    offset=pos[keep]-i-.5
    x=np.column_stack((p/[60.,20.,3.,1.],offset,np.linalg.norm(p[:,:2],axis=1)/60.))
    return keep,torch.as_tensor(x,dtype=torch.float32),torch.from_numpy(i[:,0]*100+i[:,1])


def pairs(points,rig):
    # Z-buffer includes foreground points even outside the BEV extent.
    quality=np.zeros((4,len(points)),'f4')
    xy=np.zeros((4,len(points),2),'f4')
    for j,name in enumerate(CAMERAS):
        c=rig[name]
        width,height=[int(c['attributes']['image_size_'+a]) for a in 'xy']
        assert (width,height)==(480,270)
        u,v,z=[a[0] for a in project(points[:,:3],c,[c['mount']['yaw_deg']])]
        # Resize 480x270 to 896x504 and pad 4 pixels top and bottom.
        # align_corners=False maps patch centers 7.5, 23.5, ... to token centers.
        gx=2*(u+.5)/width-1
        gy=2*((v+.5)*504/height+4)/512-1
        valid=(z>.5)&(np.abs(gx)<=1-1/56)&(np.abs(gy)<=1-1/32)
        cell=(v//4).astype(int)*120+(u//4).astype(int)
        depth=np.full(68*120,np.inf,'f4')
        np.minimum.at(depth,cell[valid],z[valid])
        valid[valid]=z[valid]<=depth[cell[valid]]+.25
        quality[j]=valid*(1-.5*np.abs(gx))
        xy[j]=np.stack([gx,gy],axis=1)
    choice=quality.argmax(0)
    ids=np.arange(len(points))
    return choice,xy[choice,ids],quality[choice,ids]


@torch.no_grad()
def sample(teacher,rig,rec,index):
    folder=Path(rec['directory'])
    stream=(folder/'samples.jsonl').read_bytes()
    assert sha256(stream).hexdigest()==rec['samples_sha256']
    row=json.loads(stream.splitlines()[index])
    for name in (*CAMERAS,'lidar'):
        assert abs(row['capture_times_s'][name]-row['sim_time_s'])<1.e-5
    mount=rig['lidar']['mount']
    assert all(abs(mount.get(k,0))<1.e-6 for k in ('roll_deg','pitch_deg','yaw_deg'))
    raw=outside_vehicle(np.load(folder/row['files']['lidar'],allow_pickle=False)).copy()
    raw[:,:3]+=np.array(mount['xyz_m'],'f4')
    assert np.isfinite(raw).all()
    keep,x,cells=native(raw)
    view,grid,w=pairs(raw,rig)
    ids=np.flatnonzero(w[keep]>0)
    if len(ids)<8:
        raise ValueError('insufficient visible returns')
    channels=[]
    for name in CAMERAS:
        image=cv2.imread(str(folder/row['files'][name]))
        assert image.shape==(270,480,3)
        im=cv2.resize(image,(896,504),interpolation=cv2.INTER_LINEAR)
        channels.append(cv2.copyMakeBorder(im,4,4,0,0,cv2.BORDER_REPLICATE)[:,:,::-1])
    rgb=torch.from_numpy(np.stack(channels)).permute(0,3,1,2).float()/255
    out=teacher.backbone.forward_features((rgb-teacher.rgb_mean)/teacher.rgb_std)
    assert out.shape==(4,1792+5,384) and teacher.backbone.num_prefix_tokens==5
    fmap=out[:,5:].transpose(1,2).reshape(4,384,32,56)
    s=keep[ids]
    g=torch.from_numpy(grid[s])
    target=F.grid_sample(fmap,g[None,:,None].expand(4,-1,-1,-1),align_corners=False)
    target=target.squeeze(-1).transpose(1,2)[view[s],np.arange(len(s))]
    assert torch.isfinite(target).all()
    return x,cells,torch.from_numpy(ids),target,torch.from_numpy(w[s])


def compare(net,records):
    rows=[]
    with torch.no_grad():
        for x,idx,tgt,weight in records:
            pred=F.normalize(net(x[idx]),dim=1)
            ref=F.normalize(tgt,dim=1)
            def avg(y):
                return float(((pred*y).sum(1)*weight).sum()/weight.sum())
            correct=avg(ref)
            shuffle=avg(ref.roll(len(ref)//2,0))
            rows.append((correct,shuffle,correct-shuffle,float(pred.std(0).mean())))
    return dict(zip(['cosine','shuffled','gap','channel_std'],np.mean(rows,axis=0).tolist()))


def save(file,data):
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2))
    tmp.replace(file)


def main(smoke):
    cv2.setNumThreads(1)
    torch.set_num_threads(6)
    torch.manual_seed(234)
    rig=json.loads(Path('/rig.json').read_bytes())['sensor_rig']
    split=json.loads(Path('/split.json').read_bytes())
    dev=json.loads(Path('/dev.json').read_bytes())
    seen=set(c['path'] for c in dev['clips'])
    assert dev['locked']==6
    train=split['train'][:(4 if smoke else 336)]
    cal=split['cal'][:(2 if smoke else 48)]
    for r in train+cal:
        assert r['path_id'] not in seen and r['min_distance_m']>=68
        seen.add(r['path_id'])
    cfg=encoder_config(MODEL,0)
    cfg['image_size']=[896,512]
    teacher=DINOv3CameraEncoder(cfg).requires_grad_(False).eval()
    teacher.load_pretrained(MODEL)
    net=NativePoints()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    log=dict(phase='start',teacher=cfg['pretraining']['weights_sha256'],sampled=0,
             training=len(train),validation=len(cal),grid=[1,128,200,100],epoch=0,
             pairs=0,updates=0,elapsed=0.,frames=[],history=[])
    begin=time.monotonic()
    val=[]
    folder=ROOT/('pilot' if smoke else 'fit')
    folder.mkdir()
    def report(phase):
        log.update(phase=phase,elapsed=time.monotonic()-begin)
        save(folder/'live.json',log)
        print(phase,log['sampled'],log['updates'],log.get('metrics',{}),flush=True)

    def records(rows,kind):
        for r in rows:
            i=int(r['samples'])//2
            x,cells,idx,tgt,w=sample(teacher,rig,r,i)
            bev,mask=net.pillars(x,cells)
            assert list(bev.shape)==log['grid'] and bool(torch.isfinite(bev).all())
            assert torch.all(bev[0,:,~mask]==0)
            log['frames'].append([kind,r['tag'],i,len(idx),int(mask.sum())])
            log['sampled']+=1
            if kind=='train':
                log['pairs']+=len(idx)
            if log['sampled']%4==0:
                report(kind)
            yield x,idx,tgt,w

    report('validation inputs')
    val.extend(records(cal,'cal'))
    log['initial']=compare(net,val)
    report('training')
    best=float('-inf')
    cache=[]
    for epoch in range(2 if smoke else 5):
        total=[]
        if epoch==0:
            batches=records(train,'train')
        else:
            batches=(cache[i] for i in torch.randperm(len(cache)).tolist())
        for x,idx,tgt,w in batches:
            if epoch==0:
                cache.append((x,idx,tgt,w))
            opt.zero_grad(set_to_none=True)
            out=net(x[idx])
            loss=((1-F.cosine_similarity(out,tgt,dim=1))*w).sum()/w.sum()
            loss.backward()
            if not log['updates']:
                assert all(p.grad is None for p in teacher.parameters())
                for module in (net.point,net.projection):
                    assert sum(float(p.grad.norm()) for p in module.parameters())>0
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total.append(float(loss.detach()))
            log['updates']+=1
            if epoch==0 and log['updates']%16==0:
                log['metrics']=compare(net,val)
                log['rolling_loss']=float(np.mean(total[-16:]))
                temp=folder/'progress.tmp'
                torch.save(dict(model=net.state_dict(),updates=log['updates'],teacher=log['teacher']),temp)
                temp.replace(folder/'progress.pt')
                report('train')
        metrics=compare(net,val)
        log.update(metrics=metrics,epoch=epoch+1)
        log['history'].append(dict(epoch=epoch+1,train=float(np.mean(total)),**metrics))
        if metrics['gap']>best:
            best=metrics['gap']
            log['best']=epoch+1
            temp=folder/'save.tmp'
            torch.save(dict(model=net.state_dict(),epoch=epoch+1,teacher=log['teacher']),temp)
            temp.replace(folder/'best.pt')
        report('epoch')
    report('done')


if __name__=='__main__':
    main('pilot' in sys.argv)
