"""Frozen MetisBEV readout experiment. Offline only, no supervision from maps or later frames."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from export_joint_projection import ground, optics
from metis_inference import load_checkpoint, MOUNT, WEIGHTS
from metis_joint_data import CAMERAS, Clip, RIG, Sensors, splits
from town15_scene_targets import outside_vehicle
from town15_fit_cache import atomic_json

ROOT = Path('/probe')
SNAP = ROOT/'frozen.pt'
SIZE = 256
KEYS = ('native','compressed','single','temporal','map')
SEED = 15443


def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def freeze():
    if not SNAP.exists():
        # latest.pt is atomically replaced. Pin one inode and retain only model weights.
        with WEIGHTS.open('rb') as f:
            ckpt = torch.load(f, map_location='cpu', weights_only=True)
        step = int(ckpt['state']['steps'])
        tmp = ROOT/'frozen.part'
        torch.save(dict(state=dict(steps=step),model=ckpt['model']), tmp)
        tmp.replace(SNAP)
        atomic_json(ROOT/'snapshot.json',dict(step=step,sha=checksum(SNAP),seed=SEED))
    lock=json.loads((ROOT/'snapshot.json').read_text())
    assert checksum(SNAP)==lock['sha']
    return lock


class Target:
    def __init__(self):
        self.xy=np.stack(np.meshgrid((np.arange(SIZE)+.5)*36/SIZE-8,
                                     (np.arange(SIZE)+.5)*32/SIZE-16,indexing='ij'),-1).astype('f4')
        self.cam=[np.array(optics(RIG[k])['matrix'],dtype='f4') for k in CAMERAS]

    def __call__(self,clip,i):
        r=clip.rows[i]
        cloud=outside_vehicle(np.load(clip.folder/r['files']['lidar'],allow_pickle=False))
        points=(cloud[:,:3]@MOUNT[:3,:3].T+MOUNT[:3,3]).astype('f4')
        heights,_,_=ground(points)
        z=cv2.remap(heights.reshape(65,65).astype('f4'),
                    (self.xy[:,:,1]+16)*2,(self.xy[:,:,0]+8)*64/36,cv2.INTER_LINEAR)
        xyz=np.concatenate([self.xy,z[:,:,None]],axis=-1)
        # Require nearby LiDAR ground support. Exclude elevated hits and their occlusion shadows.
        a,b=np.floor((points[:,:2]+[8,16])*[SIZE/36,SIZE/32]).astype(int).T
        keep=(a>=0)&(a<SIZE)&(b>=0)&(b<SIZE)
        a,b=a[keep],b[keep]
        residual=points[keep,2]-z[a,b]
        ground_hits=np.ones((SIZE,SIZE),'u1')
        good=np.abs(residual)<.16
        ground_hits[a[good],b[good]]=0
        x,y=self.xy.transpose(2,0,1)
        support=cv2.distanceTransform(ground_hits,cv2.DIST_L2,5)*.14 < (.55+.072*np.hypot(x,y))
        blockers=np.ones_like(ground_hits)
        high=residual>.23
        blockers[a[high],b[high]]=0
        valid=support&(cv2.distanceTransform(blockers,cv2.DIST_L2,3)>2.25)
        valid&=(np.abs(x)>3.28)|(np.abs(y)>1.33)
        best=np.full(z.shape,np.inf,'f4')
        result=np.zeros((SIZE,SIZE,3),'u1')
        for j,m in enumerate(self.cam):
            image=clip.recent[i][0][j].transpose(1,2,0)
            h,w=image.shape[:2]
            u,v,d=(xyz@m[:,:3].T+m[:,3]).transpose(2,0,1)
            u=u/d.clip(.01);v=v/d.clip(.01)
            cost=((u-w*.5)/w)**2+((v-h*.5)/w)**2
            ok=valid&(d>.7)&(u>=2)&(u<w-2)&(v>=2)&(v<h-5)&(cost<best)
            # Forward-project measured obstacles to this camera, rejecting farther ground.
            pu,pv,pd=(points[keep][high]@m[:,:3].T+m[:,3]).T
            pu=np.rint(pu/pd.clip(.01)).astype(int);pv=np.rint(pv/pd.clip(.01)).astype(int)
            inside=(pd>.25)&(pu>=0)&(pu<w)&(pv>=0)&(pv<h)
            buf=np.full((h,w),1.e4,'f4')
            np.minimum.at(buf,(pv[inside],pu[inside]),pd[inside])
            front=cv2.erode(buf,np.ones((11,9),'u1'))
            ok&=d<=cv2.remap(front,u,v,cv2.INTER_NEAREST,borderValue=0)+.3
            rgb=cv2.remap(image,u,v,cv2.INTER_LINEAR)
            result[ok]=rgb[ok]
            best[ok]=cost[ok]
        mask=np.isfinite(best)
        assert mask.mean()>.015, (clip.e['tag'],i,mask.mean())
        return np.dstack((result,mask.astype('u1')*255))


class Capture:
    def __init__(self):
        torch.set_num_threads(5)
        self.net,self.step=load_checkpoint(SNAP)
        self.sensors=Sensors()
        self.target=Target()
        self.values={}
        self.net.compress.register_forward_hook(self.compress)
        self.net.map.register_forward_hook(self.fusion)
        decode=self.net.scene.decode
        def intercept(features,detail,returns):
            if 'aligned' not in self.values:
                self.values.update(one=features,detail1=detail)
            else:
                self.values.update(detail2=detail)
            return decode(features,detail,returns)
        self.net.scene.decode=intercept

    def compress(self,layer,args,out):
        self.values.update(native=args[0],compressed=out)

    def fusion(self,layer,args,out):
        self.values.update(aligned=args[0],mapped=out)

    @torch.inference_mode()
    def run(self,entry,begin,count,split,folder):
        assert not self.net.training and not any(p.requires_grad for p in self.net.parameters())
        clip=Clip(entry,self.sensors,inputs_only=True)
        assert not hasattr(clip,'labels')
        tag=entry['tag']
        folder.mkdir(exist_ok=True)
        memory=None
        batches=[]
        # Four preceding timestamps warm up recurrence. Only historical indices are permitted.
        for a in range(max(0,begin-4),begin+count,8):
            b=min(a+8,begin+count)
            x=clip.batch(a,b,'cpu')
            self.values.clear()
            out=self.net(x,memory)
            memory=out['memory'].detach()
            ids=x['back'][:,1]
            v=self.values
            v['native']=v['native'][ids]
            v['compressed']=v['compressed'][ids]
            first=max(a,begin)
            if first>=b:continue
            arrays={k:t[first-a:].float().numpy().astype('f2') for k,t in v.items()}
            arrays['target']=np.stack([self.target(clip,i) for i in range(first,b)])
            batches.append(arrays)
        pack={k:np.concatenate([v[k] for v in batches]) for k in batches[0]}
        assert all(len(val)==count and np.isfinite(val).all() for val in pack.values())
        assert pack['native'].shape[1:]==(16,256,256) and pack['compressed'].shape[1:]==(12,64,64)
        rows=[dict(index=i,frame=clip.rows[i]['frame'],time=clip.rows[i]['sim_time_s']) for i in range(begin,begin+count)]
        record=dict(tag=tag,route=entry['route'],sha=entry['sha'],split=split,start=begin,
                    count=count,step=self.step,rows=rows,coverage=float(pack['target'][...,3].mean()/255))
        for key,val in pack.items():
            np.save(folder/(tag+'-'+key+'.npy'),val)
        atomic_json(folder/(tag+'.json'),record)
        print('extracted',tag,split,begin,count,round(record['coverage'],3),flush=True)
        return record


def plan():
    train,dev=splits()
    rng=np.random.default_rng(SEED)
    selected=[]
    for part,n in [('scale',30),('expert',10)]:
        pool=[v for v in train if v['name']==part and v['tag'] not in ('scale-99','expert-5')]
        for i in rng.choice(len(pool),n,replace=False):
            e=pool[i]
            selected.append((e,int(rng.integers(5,e['end']-e['begin']-16)),16,'train'))
    selected.extend((e,94 if e['tag']=='dev-308' else (e['end']-e['begin']-24)//2,24,'dev')
                    for e in [next(v for v in dev if v['tag']=='dev-308')]+
                    [v for v in dev if v['tag']!='dev-308'][::6][:7])
    for tag,start in [('scale-99',40),('expert-5',64)]:
        selected.append((next(e for e in train if e['tag']==tag),start,16,'demo'))
    assert len(set(e['sha'] for e,*_ in selected))==len(selected)
    return selected


def collect(work):
    worker=Capture()
    folder=ROOT/'cache'
    records=[]
    for e,a,n,split in work:
        f=folder/(e['tag']+'.json')
        if f.exists():
            data=json.loads(f.read_text())
            assert (data['sha'],data['start'],data['count'],data['split'],data['step'])==(e['sha'],a,n,split,worker.step)
        else:
            data=worker.run(e,a,n,split,folder)
        records.append(data)
    return records


# Every decoder reads a 64x64 tensor, adapts its channel count, then reconstructs
# the 4x4 subpixels of each cell. The native space-to-depth operation is lossless.
def arrays(rec, key):
    return torch.from_numpy(np.load(ROOT/'cache'/(rec['tag']+'-'+key+'.npy'))).float()


def features(rec, stage):
    if stage in ('mixed','separate'):
        # Frozen diagnostics only. Single-frame detail is [current, aligned duplicate].
        # Keep the same 72 channels as single but replace that duplicate with the
        # uncombined native projection. Undo the measured 0.1 residual in float32.
        current=arrays(rec,'detail1')[:,:12]
        if stage=='mixed':
            return current
        native=arrays(rec,'compressed')
        main=F.interpolate(arrays(rec,'one'),(64,64),mode='bilinear',align_corners=False)
        return torch.cat((current-.1*native,native,main),1)
    if stage in ('spatial','spatialDetail'):
        main=F.interpolate(arrays(rec,'spatial'),(64,64),mode='bilinear',align_corners=False)
        return main if stage=='spatial' else torch.cat((arrays(rec,'spatialDetail'),main),1)
    if stage=='native':
        return F.pixel_unshuffle(arrays(rec,'native'),4)
    if stage=='compressed':
        return arrays(rec,stage)
    base={'single':'one','temporal':'aligned','map':'mapped'}[stage]
    detail=arrays(rec,'detail1' if stage=='single' else 'detail2')
    return torch.cat((detail,F.interpolate(arrays(rec,base),(64,64),mode='bilinear',align_corners=False)),1)


class Decoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.adapt=nn.Conv2d(channels,64,1)
        self.context=nn.Sequential(nn.SiLU(),nn.Conv2d(64,40,3,padding=1),nn.SiLU(),nn.Conv2d(40,64,3,padding=1))
        self.out=nn.Sequential(nn.SiLU(),nn.Conv2d(64,48,1),nn.PixelShuffle(4))

    def forward(self,x):
        h=self.adapt(x)
        return self.out(h+self.context(h))*.20+.38


def crops(x,ids,i,j,width):
    a=torch.arange(width)
    return x[ids[:,None,None],i[:,None,None]+a[None,:,None],j[:,None,None]+a[None,None,:]].permute(0,3,1,2)


def readout_loss(rgb,target):
    # No vector labels or SD-derived targets. Differences require both pixels to be visible.
    ref,mask=target[:,:3],target[:,3:4]
    diff=rgb-ref
    loss=diff.abs().mean(1,keepdim=True)
    value=(loss*mask).sum()/mask.sum().clamp_min(1)
    for dim in (2,3):
        valid=mask.narrow(dim,0,mask.shape[dim]-1)*mask.narrow(dim,1,mask.shape[dim]-1)
        detail=diff.diff(dim=dim).abs().mean(1,keepdim=True)
        scale=1+4*ref.mean(1,keepdim=True).diff(dim=dim).abs().clamp_max(.5)
        value=value+.7*(valid*detail*scale).sum()/valid.sum().clamp_min(1)
    return value


def fit_one(stage, *, root=ROOT, reader=features):
    torch.set_num_threads(5)
    torch.manual_seed(SEED)
    cv2.setNumThreads(1)
    start=time.time()
    data=json.loads((root/'dataset.json').read_text())
    fit=[r for r in data['records'] if r['split']=='train']
    check=[r for r in data['records'] if r['split']!='train']
    x=torch.cat([reader(r,stage) for r in fit],0).permute(0,2,3,1).contiguous()
    # Fit channel normalization on training clips only.
    mean=x.mean((0,1,2))
    std=x.std((0,1,2)).clamp_min(.0002)
    x.sub_(mean).div_(std).clamp_(-7,7)
    y=torch.cat([arrays(r,'target') for r in fit],0).div_(255)
    net=Decoder(x.shape[-1]).to(memory_format=torch.channels_last)
    optim=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.0001)
    epochs=28
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optim,epochs,eta_min=.00015)
    rng=torch.Generator().manual_seed(SEED)
    history=[]
    count=sum(p.numel() for p in net.parameters())
    for epoch in range(epochs):
        losses=[]
        for ids in torch.randperm(len(x),generator=rng).split(32):
            a,b=torch.randint(49,(2,len(ids)),generator=rng)
            inputs=crops(x,ids,a,b,16)
            targets=crops(y,ids,a*4,b*4,64)
            optim.zero_grad(set_to_none=True)
            loss=readout_loss(net(inputs),targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            optim.step()
            losses.append(loss.detach())
        schedule.step()
        history.append(round(torch.stack(losses).mean().item(),6))
        assert math.isfinite(history[-1])
        if epoch in (0,3,7,13,20,27):
            print('fit',stage,epoch+1,history[-1],round(time.time()-start,1),flush=True)
        atomic_json(root/(stage+'-progress.json'),dict(epoch=epoch+1,epochs=epochs,history=history))
    net.eval()
    state=dict(stage=stage,parameters=count,mean=mean,std=std,net=net.state_dict(),step=data['step'],
               sha=data['sha'],history=history,channels=len(mean))
    torch.save(state,root/(stage+'.pt'))
    with torch.inference_mode():
        for rec in check:
            z=reader(rec,stage)
            z=((z-mean[None,:,None,None])/std[None,:,None,None]).clamp(-7,7)
            pred=net(z).clamp(0,1).permute(0,2,3,1).mul(255).round().byte().numpy()
            np.save(root/'outputs'/(rec['tag']+'-'+stage+'.npy'),pred)
    return dict(stage=stage,params=count,history=history,seconds=round(time.time()-start,2))


def train_decoders():
    (ROOT/'outputs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        logs=list(pool.map(fit_one,KEYS))
    atomic_json(ROOT/'fit.json',logs)
    print([(r['stage'],r['params'],r['history'][0],r['history'][-1]) for r in logs])


def lane_region(record):
    # Open only after all training has finished. Score visible camera detail near offline
    # paint polylines, never use the polyline itself as a reconstruction target.
    from metis_joint_data import table, KINDS
    from traffic_vectors import SIZE as GRID, CELL, ORIGIN, MAX_OFFSET_M
    from town15_element_targets import SHAPES
    masks=np.zeros((record['count'],SIZE,SIZE),'u1')
    if record['split']!='dev':
        return masks.astype(bool)
    entry=next(e for e in splits()[1] if e['tag']==record['tag'])
    a=entry['begin']+record['start']
    ids=slice(a,a+len(masks))
    assert table('dev','frame')[ids].tolist()==[r['frame'] for r in record['rows']]
    cells=table('dev','cells')[ids]
    pts=table('dev','points')[ids]
    for name in ('center_line','lane_divider','edge_line'):
        j=KINDS.index(name)
        for frame,k in np.argwhere(cells[:,j]>=0):
            center=(np.array(divmod(int(cells[frame,j,k]),GRID[1]))+.5)*CELL+ORIGIN
            points=pts[frame,j,k,:SHAPES[name]].astype('f4')*MAX_OFFSET_M+center
            xy=np.rint((points-ORIGIN)*[SIZE/36,SIZE/32]-.5).astype('i4')
            cv2.polylines(masks[frame],[xy[:,::-1].copy()],False,1,7)
    return masks.astype(bool)


def gradients(rgb):
    grey=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f4')
    dx=cv2.Sobel(grey,cv2.CV_32F,1,0,ksize=3)
    dy=cv2.Sobel(grey,cv2.CV_32F,0,1,ksize=3)
    return np.stack((dx,dy),-1)/8


def metrics(ref,estimate,mask,band,threshold=12):
    m=mask.astype(bool)
    kernel=np.ones((3,3),'u1')
    keep=(cv2.erode(mask.astype('u1'),kernel)>0)&band.astype(bool)
    x,y=gradients(ref),gradients(estimate)
    def edge(v):
        return ((np.linalg.norm(v,axis=2)>=threshold)&keep).astype('u1')
    a,b=edge(x),edge(y)
    return np.array([np.abs(ref.astype('f4')-estimate).sum(-1)[m].sum(dtype='f8'),3*m.sum(),
                a.sum(),b.sum(),(a*cv2.dilate(b,kernel)).sum(),(b*cv2.dilate(a,kernel)).sum(),
                (x[keep]*y[keep]).sum(),(x[keep]**2).sum(),(y[keep]**2).sum(),keep.sum()],dtype='f8')


def summarize(total):
    err,n,a,b,hit,matched,dot,xx,yy,pixels=map(float,total)
    p,r=matched/max(1,b),hit/max(1,a)
    return dict(mae=round(err/n,3),reference=int(a),predicted=int(b),lanePixels=int(pixels),
                f1=round(200*p*r/max(1e-10,p+r),2) if a else None,
                recall=round(100*r,2) if a else None,precision=round(100*p,2) if a else None,
                corr=round(dot/max(1.,math.sqrt(xx*yy)),4) if xx else None)


def verify(keys=KEYS, folder_name='viewer',extra_logs=()):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    lock=freeze()
    dataset=json.loads((ROOT/'dataset.json').read_text())
    logs=json.loads((ROOT/'fit.json').read_text())
    logs.extend(extra_logs)
    assert len(logs)==len(keys) and dataset['sha']==lock['sha']
    examples=[r for r in dataset['records'] if r['split']!='train']
    public=ROOT/folder_name
    public.mkdir(exist_ok=True)
    total=np.zeros((len(keys),10))
    cases=[]
    for rec in examples:
        tag=rec['tag']
        assert rec['step']==lock['step']
        ref=np.load(ROOT/'cache'/(tag+'-target.npy'))
        out=[np.load(ROOT/'outputs'/(tag+'-'+stage+'.npy')) for stage in keys]
        band=lane_region(rec)
        roll=np.zeros_like(total)
        folder=public/tag
        folder.mkdir(exist_ok=True)
        for i,row in enumerate(rec['rows']):
            rgb=ref[i,:,:,:3].copy()
            mask=ref[i,:,:,3]>0
            pred=[o[i] for o in out]
            stats=np.stack([metrics(rgb,v,mask,band[i]) for v in pred])
            roll+=stats
            # RGBA strips, one original-resolution image per column, same mask and geometry.
            stack=np.concatenate([rgb,*pred],axis=1)[::-1].copy()
            alpha=np.tile(mask[::-1],(1,1+len(keys)))
            stack[~alpha]=0
            rgba=np.dstack([stack,alpha.astype('u1')*255])
            path=folder/(str(row['index'])+'.png')
            assert cv2.imwrite(str(path),rgba[:,:,[2,1,0,3]],[cv2.IMWRITE_PNG_COMPRESSION,2])
            if i==0:
                check=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
                assert np.array_equal(rgba,check[:,:,[2,1,0,3]])
            row.update(coverage=round(mask.mean()*100,1),metrics=[summarize(s) for s in stats])
        rec['metrics']=[summarize(s) for s in roll]
        if rec['split']=='dev':
            total+=roll
            cases.append([v['f1'] for v in rec['metrics']])
        print(tag,[v['f1'] for v in rec['metrics']],flush=True)
    for stage in keys:
        checkpoint=torch.load(ROOT/(stage+'.pt'),weights_only=True,map_location='cpu')
        assert checkpoint['sha']==lock['sha'] and checkpoint['step']==lock['step']
        dec=Decoder(checkpoint['channels'])
        dec.load_state_dict(checkpoint['net'],strict=True)
        dec.eval()
        with torch.inference_mode():
            x=features(examples[0],stage)[:2]
            z=((x-checkpoint['mean'][None,:,None,None])/checkpoint['std'][None,:,None,None]).clamp(-7,7)
            result=dec(z).clamp(0,1).permute(0,2,3,1).mul(255).round().byte().numpy()
            saved=np.load(ROOT/'outputs'/(examples[0]['tag']+'-'+stage+'.npy'))[:2]
            assert np.max(np.abs(result.astype(int)-saved))<=1
    report=dict(**lock,records=examples,keys=keys,logs=logs,summary=[summarize(s) for s in total],
                train=sum(r['count'] for r in dataset['records'] if r['split']=='train'),
                dev=sum(r['count'] for r in examples if r['split']=='dev'))
    assert report['train']==640 and report['dev']==192
    atomic_json(public/'report.json',report)
    print('verified',lock['sha'],report['train'],report['dev'],report['summary'])


@torch.inference_mode()
def spatial_cache(records):
    # Direct readout of encode_spatial_bev, before adding native, outer context or memory.
    torch.set_num_threads(5)
    cv2.setNumThreads(1)
    net,step=load_checkpoint(SNAP)
    enc=net.scene.encoder
    sensors=Sensors()
    source={e['tag']:e for group in splits() for e in group}
    for record in records:
        tag=record['tag']
        e=source[tag]
        clip=Clip(e,sensors,inputs_only=True)
        start=record['start']
        stop=start+record['count']
        assert step==record['step'] and e['sha']==record['sha']
        assert [r['frame'] for r in clip.rows[start:stop]]==[r['frame'] for r in record['rows']]
        parts=[]
        for a in range(start,stop,8):
            rows=clip.rows[a:min(a+8,stop)]
            # Only synchronous calibrated RGB and LiDAR are supplied to the encoder.
            rgb,cloud=zip(*(sensors.raw(clip.folder,r)[:2] for r in rows))
            spatial,detail,_=enc.encode_spatial_bev(torch.from_numpy(np.stack(rgb)),
                torch.from_numpy(np.stack(cloud)).float(),return_detail=True,
                camera_calibration=net.rig.expand(len(rows),-1,-1))
            assert spatial.shape[1:]==(24,32,32) and detail.shape[1:]==(12,64,64)
            parts.append((spatial,detail))
        for key,col in zip(EXTRA,zip(*parts),strict=True):
            values=torch.cat(col).float().numpy().astype('f2')
            assert np.isfinite(values).all()
            np.save(ROOT/'cache'/(tag+'-'+key+'.npy'),values)
        print('spatial',tag,stop-start,flush=True)


EXTRA=('spatial','spatialDetail')
READOUT_KEYS=EXTRA+('mixed','separate')


def spatial_experiment(stage):
    records=json.loads((ROOT/'dataset.json').read_text())['records']
    if stage=='reconspatial':
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(spatial_cache,[records[j::3] for j in range(3)]))
    elif stage=='reconspatialfit':
        with ProcessPoolExecutor(max_workers=2) as pool:
            logs=list(pool.map(fit_one,READOUT_KEYS))
        atomic_json(ROOT/'spatial-fit.json',logs)
    elif stage=='reconall':
        verify(KEYS+READOUT_KEYS,'review',json.loads((ROOT/'spatial-fit.json').read_text()))


def audit(lock):
    """Repeat edge scoring at three thresholds and check the residual scale."""
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    path=ROOT/'review'/'report.json'
    report=json.loads(path.read_text())
    keys=report['keys']
    assert report['sha']==lock['sha'] and tuple(keys)==KEYS+READOUT_KEYS
    totals={n:np.zeros((len(keys),10)) for n in (4,8,12)}
    area=[]
    marked=0
    energy=np.zeros(3)
    for rec in report['records']:
        if rec['split']!='dev':
            continue
        original=arrays(rec,'spatialDetail')
        residual=.1*arrays(rec,'compressed')
        delta=arrays(rec,'detail1')[:,:12]-residual-original
        energy+=[v.square().sum(dtype=torch.float64).item() for v in (original,residual,delta)]
        ref=np.load(ROOT/'cache'/(rec['tag']+'-target.npy'))
        preds=[np.load(ROOT/'outputs'/(rec['tag']+'-'+k+'.npy')) for k in keys]
        for i,(target,band) in enumerate(zip(ref,lane_region(rec),strict=True)):
            mask=target[:,:,3]>0
            area.append(mask.mean())
            for threshold,total in totals.items():
                score=np.stack([metrics(target[:,:,:3],v[i],mask,band,threshold) for v in preds])
                total+=score
            marked+=int(score[0,2]>0)
    assert len(area)==report['dev'] and [summarize(t) for t in totals[12]]==report['summary']
    sweep={str(n):{k:summarize(t)['f1'] for k,t in zip(keys,rows,strict=True)} for n,rows in totals.items()}
    report['audit']=dict(visiblePct=round(100*np.mean(area),2),marked=marked,edgeF1=sweep,
        residualPct=round(100*math.sqrt(energy[1]/energy[0]),4),
        subtractionRms=round(math.sqrt(energy[2]/(len(area)*12*64*64)),7))
    atomic_json(path,report)
    print(report['audit'])


def main(stage):
    start=time.time()
    lock=freeze()
    print('pinned',lock,flush=True)
    if stage in ('reconspatial','reconspatialfit','reconall'):
        return spatial_experiment(stage)
    if stage=='reconaudit':
        return audit(lock)
    if stage=='reconpilot':
        return Capture().run(plan()[0][0],8,4,'pilot',ROOT/'pilot')
    if stage=='recondata':
        todo=plan()
        with ProcessPoolExecutor(max_workers=3) as pool:
            result=list(pool.map(collect,[todo[j::3] for j in range(3)]))
        records=sorted(sum(result,[]),key=lambda e:e['tag'])
        atomic_json(ROOT/'dataset.json',dict(**lock,records=records,seconds=time.time()-start))
        print(len(records),sum(e['count'] for e in records),time.time()-start)
    if stage=='reconfit':
        train_decoders()
    if stage=='reconcheck':
        verify()


if __name__=='__main__':
    main(sys.argv[1])
