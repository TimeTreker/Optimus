"""Frozen camera-parameter diagnostics. No GT geometry, action, or future inputs."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from pathlib import Path
import gzip
import hashlib
import json
import sys
import time

import cv2
import numpy as np
import torch

from check_metis_camera_estimates import errors
from diagnose_metis_calibration import offset
from metis_joint_data import CAMERAS, Clip, Sensors, splits
from metis_inference import load_checkpoint
from town15_fit_cache import atomic_json

ROOT=Path('/joint')
VIEW=ROOT/'viewer'
PARENT=Path('/previous')
CAL=VIEW/'control-calibration'
KEYS=('base','query','camera','context')
CASES=('nominal','yaw','mount')
FIELDS=('position_cm','yaw_deg','pitch_deg','roll_deg','fov_deg')
TARGET=55040


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def simulated(net):
    enc=net.scene.encoder
    return torch.stack((net.rig,enc.camera_parameters(offset()),enc.camera_parameters(offset(True))))


def diagnostic(reference,coarse,pred,valid):
    # Dimensions are frames x conditions x cameras x parameters.
    assert pred.shape[1:]==(3,4,9) and torch.isfinite(pred).all()
    diff=errors(pred,reference)
    start=errors(coarse,reference)
    improve=(diff[...,1]<start[...,1]-1.e-5).float()
    values=torch.cat((diff,improve[...,None],valid.float()[...,None]),-1)
    return dict(metrics=values.double().sum((0,2)).tolist(),
                yaw=pred[...,3].rad2deg().numpy().round(4).tolist(),
                active=valid.to(torch.int).tolist())


def combine(entries):
    result={}
    for key in entries[0]['metrics']:
        total=np.sum([v['metrics'][key] for v in entries],axis=0)
        n=sum(v['n'] for v in entries)*4
        result[key]={k:dict(zip(FIELDS,(row[:5]/n).tolist(),strict=True),n=n,
                            improved=int(row[5]),active=int(row[6])) for k,row in zip(CASES,total,strict=True)}
    return result


def init(signatures):
    global controls,versions
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    versions=signatures
    controls={}
    for arm in KEYS[:2]:
        net,step=load_checkpoint(PARENT/(arm+'.pt'))
        assert step==TARGET and net.camera_map is None
        controls[arm]=(net.scene.encoder,simulated(net))


@torch.inference_mode()
def control_clip(e,pilot=False):
    path=CAL/(e['tag']+'.json')
    framepath=CAL/(e['tag']+'.json.gz')
    if not pilot and path.exists() and framepath.exists():
        old=load(path)
        assert old['sha']==e['sha'] and old['model']==versions
        return old
    # Frame IDs and capture synchrony are checked by the shared clip reader.
    clip=Clip(e,None,inputs_only=True)
    n=min(clip.size,16) if pilot else clip.size
    records=[dict(frame=row['frame']) for row in clip.rows[:n]]
    totals={}
    for a in range(0,n,8):
        b=min(n,a+8)
        images=np.stack([cv2.imread(str(clip.folder/r['files'][cam])) for r in clip.rows[a:b] for cam in CAMERAS])
        rgb=torch.from_numpy(images[...,::-1].copy()).permute(0,3,1,2).float()/255.
        for arm,(enc,rigs) in controls.items():
            lift=enc.camera_lift
            raw=lift.image_grid(rgb,enc.encode_camera_images(rgb))
            tokens=raw.flatten(2).transpose(1,2).reshape(b-a,4,-1,raw.shape[1])
            pred=torch.stack([lift.calibration_hint.adjusted(tokens,rig.expand(b-a,-1,-1))[0] for rig in rigs],1)
            out=diagnostic(rigs[0],rigs,pred,torch.ones_like(pred[...,0],dtype=torch.bool))
            totals[arm]=totals.get(arm,0)+np.array(out['metrics'])
            for i in range(a,b):
                records[i][arm]=out['yaw'][i-a]
    item=dict(tag=e['tag'],sha=e['sha'],n=n,model=versions,metrics={k:v.tolist() for k,v in totals.items()})
    if not pilot:
        tmp=framepath.with_suffix('.part')
        with gzip.open(tmp,'wt',compresslevel=1) as f:
            json.dump(records,f,separators=(',',':'))
        tmp.replace(framepath)
        atomic_json(path,item)
    return item


def patch_trace(net,cam):
    # For each camera and ground cell, store nine weights in unfold order and the
    # normalized image sampling point. 255,255 = outside, 255,0 = blocked by LiDAR.
    (prob,valid),=cam['trace']
    grid,mask=net.camera_map.project(cam['adjusted'])
    assert torch.equal(prob.sum(2,keepdim=True),cam['mass'])
    coords=((grid+1)*127).round().clamp(0,254).byte()
    veto=coords.new_tensor([255,0])
    coords=torch.where(valid.squeeze(2)[...,None].bool(),coords,veto)
    coords=torch.where(mask.squeeze(2)[...,None].bool(),coords,255)
    w=(prob.movedim(2,-1)*255).round().byte()
    return torch.cat((w,coords),-1).numpy()


def legacy_capture(net):
    net.camera_map.trace_enabled=True
    # Observe the original internal hint separately from the physical residual estimator.
    inputs=[]
    hook=net.scene.encoder.camera_lift.calibration_hint.register_forward_pre_hook(
        lambda module,args: inputs.append(args[0]))
    return inputs,hook


@torch.inference_mode()
def new_diagnostics(net,x,out,inputs,rigs):
    cam=out['camera']
    indices=x['back'][:,1]
    n=len(indices)
    tokens=inputs.pop()[indices]
    assert not inputs
    legacy=net.scene.encoder.camera_lift.calibration_hint
    old=torch.stack([legacy.adjusted(tokens,p.expand(n,-1,-1))[0] for p in rigs],1)
    baseline=diagnostic(rigs[0],rigs,old,torch.ones_like(old[...,0],dtype=torch.bool))
    # A controlled single-frame metadata error. Every condition starts from the same
    # already committed past. The two counterfactual estimates cannot change the next frame.
    results=[(cam['adjusted'],cam['valid'])]
    for coarse in rigs[1:]:
        results.append(net.camera_map.estimate(cam['images'],coarse.expand(n,-1,-1),
                                               x['lidar'][indices].float(),cam['past']))
    pred,valid=(torch.stack(p,1) for p in zip(*results))
    stats=diagnostic(rigs[0],rigs,pred,valid[...,0])
    mass=cam['mass'][:,:,0]
    # Encode the per-camera history attention mass, excluding the abstention option.
    weights=torch.round(mass.clamp(0,1)*255).byte().flatten(2).numpy()
    if not torch.isfinite(mass).all():
        raise ValueError('invalid attention')
    return stats,baseline,weights


def run(pilot,workers):
    dev=splits()[1]
    sig={k:digest(PARENT/(k+'.pt')) for k in KEYS[:2]}
    old=load(PARENT/'viewer/paired-summary.json')
    for k in sig:
        assert sig[k]==old['sha'][k] and old['frames']==9598
    if pilot:
        init(sig)
        torch.set_num_threads(3)
        e=next(e for e in dev if e['tag']=='dev-308')
        item=control_clip(e,pilot=True)
        assert item['n']==16 and combine([item])['base']['yaw']['n']==64
        print('control probe passed',flush=True)
        return
    CAL.mkdir(exist_ok=True)
    items=[]
    with ProcessPoolExecutor(workers,initializer=init,initargs=(sig,)) as pool:
        jobs=[pool.submit(control_clip,e) for e in dev]
        for future in as_completed(jobs):
            items.append(future.result())
            frames=sum(i['n'] for i in items)
            complete=len(items)==len(dev)
            assert not complete or frames==9598
            atomic_json(VIEW/'control-calibration.json',dict(arm='control',model=sig,frames=frames,
                        step=TARGET,clips=items,complete=complete,summary=combine(items)))
            print(len(items),frames,flush=True)


if __name__=='__main__':
    run(sys.argv[1]=='pilot',int(sys.argv[2]) if len(sys.argv)>2 else 8)
