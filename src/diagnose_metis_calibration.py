"""Offline sensitivity of a frozen Town15 model to camera metadata errors.

Pixels, motion and LiDAR are fixed. This simulates wrong metadata, not another vehicle.
No condition sees the scoring targets during inference.
"""
from collections import Counter
from copy import deepcopy
import hashlib
import math
import sys
import time

import torch
import numpy as np

from bev_policy import CAMERAS, camera_projection
from learned_camera_lift import IMAGE_TOKENS
from metis_inference import load_checkpoint
from metis_joint_data import RIG, Clip, Sensors, splits
from native_raster import Raster
from score_metis_query import ROOT, PUB, ref, graph_stats, report, atomic_json

CONDITIONS=('nominal','no_hint','hint_yaw','grid_yaw','both_yaw','mount_error')


def offset(mount=False):
    rig=deepcopy(RIG)
    for name,sign in zip(CAMERAS,(1,-1,1,-1),strict=True):
        m=rig[name]['mount']
        m['yaw_deg']+=sign*1.
        if mount:
            m['pitch_deg']+=sign*1.
            m['xyz_m']=[*m['xyz_m'][:2],m['xyz_m'][2]+.15]
            optics=rig[name]['attributes']
            optics['fov']=float(optics['fov'])+3*sign
    return rig


def attention_support():
    # Compare to uniform on the same visible tokens. This is a ground proxy only.
    h,w=IMAGE_TOKENS
    uv,mask=camera_projection(RIG,height_m=0.)
    xy=((uv+1)*torch.tensor([w,h])*.5).floor()
    y,x=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
    pixels=torch.stack((x,y),-1).flatten(0,1)
    close=((xy[...,None,:]-pixels).abs()<=1).all(-1)&mask.bool()[...,None]
    return close.permute(1,2,0,3).reshape(1024,-1)


def inspect_attention(args,attn,low,mask,summary):
    q,k,v=args
    # Repeat just the attention readout with weights enabled, no effect on the forward path.
    for i,valid in enumerate(low):
        ind=(valid&mask.any(1)).nonzero().flatten()
        if not len(ind):
            continue
        _,weights=attn(q[i:i+1,ind],k[i:i+1],v[i:i+1],need_weights=True)
        rows=mask[ind]
        summary.update(dict(queries=len(ind),mass=float((weights[0]*rows).sum()),
                            uniform=float(rows.float().mean(1).sum())))


@torch.inference_mode()
def evaluate(name):
    torch.set_num_threads(3)
    assert name in ('start','query')
    path=ROOT/(name+'.pt')
    while name=='query' and not path.exists():
        time.sleep(20)
    with path.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    net,step=load_checkpoint(path)
    assert step==dict(start=54784,query=55040)[name]
    assert net.scene.encoder.camera_lift.calibration_hint is not None
    attention=net.scene.encoder.camera_lift.attention
    expected=attention_support()
    rigs={k:offset(k=='mount_error') if k in ('hint_yaw','both_yaw','mount_error') else RIG for k in CONDITIONS}
    metadata={k:net.scene.encoder.camera_parameters(rig).clone() for k,rig in rigs.items()}
    metadata['no_hint'].fill_(torch.nan)
    sensor=Sensors()
    cameras={'nominal':sensor.native,'grid_yaw':Raster(offset(),256),
             'mount_error':Raster(offset(True),256)}
    dev=splits()[1]
    clips=[next(e for e in dev if e['tag']=='dev-308')]+[v for v in dev if v['tag']!='dev-308'][::6][:7]
    metrics={k:{v:Counter() for v in ('direct','fused')} for k in CONDITIONS}
    shifts={k:{v:[] for v in ('direct','fused')} for k in CONDITIONS}
    attention_stats={k:Counter() for k in ('nominal','no_hint','hint_yaw')}
    windows=[]
    for e in clips:
        clip=Clip(e,sensor,inputs_only=True)
        begin=94 if e['tag']=='dev-308' else (clip.size-24)//2
        windows.append([e['tag'],begin,begin+24])
        memory={k:None for k in CONDITIONS}
        for a in range(begin-4,begin+24,8):
            b=min(begin+24,a+8)
            samples={}
            for mode,raster in cameras.items():
                sensor.native=raster
                clip.recent={}
                batch=clip.batch(a,b,'cpu')
                if samples:
                    assert all(torch.equal(samples['nominal'][k],v) for k,v in batch.items() if k!='native')
                    assert torch.equal(samples['nominal']['native'][...,3:],batch['native'][...,3:])
                samples[mode]=batch
            baseline={}
            for k in CONDITIONS:
                net.rig.copy_(metadata[k])
                x=samples['grid_yaw' if k in ('grid_yaw','both_yaw') else 'mount_error' if k=='mount_error' else 'nominal']
                trace=[]
                if k in attention_stats:
                    h=attention.register_forward_pre_hook(lambda module,args: trace.append(args))
                out=net(x,memory[k])
                memory[k]=out['memory']
                if k in attention_stats:
                    h.remove()
                    assert len(trace)==1
                    ix=x['back'][max(0,begin-a):,1]
                    lidar=x['lidar'][ix]
                    valid=(lidar[:,0]>0)&(lidar[:,1:4].sum(1)==0)
                    inspect_attention([v[ix] for v in trace[0]],attention,valid.flatten(1),expected,attention_stats[k])
                for side in ('direct','fused'):
                    lane=out[side]['traffic']['lanes']
                    if k=='nominal':
                        baseline[side]=lane
                    original=baseline[side]
                    for j in range(max(a,begin),b):
                        i=j-a
                        g=net.scene.traffic.graph.decode(lane,i)
                        truth=ref(e,j,clip.rows[j]['frame'])
                        metrics[k][side].update(graph_stats(g,truth))
                        # Compare identical query IDs selected by the nominal run, even if now unpublished.
                        ids=[v['id'] for v in net.scene.traffic.graph.decode(original,i)['lanes']]
                        d=(lane['center'][i,ids]-original['center'][i,ids]).norm(dim=-1).mean(-1)
                        shifts[k][side].extend(d.tolist())
            print(name,e['tag'],b,flush=True)
    result={}
    for k in CONDITIONS:
        result[k]={}
        for side in ('direct','fused'):
            scores=report(metrics[k][side])
            assert scores['frames']==192 and scores['target_lanes']==707 and scores['target_edges']==236
            delta=np.array(shifts[k][side])
            result[k][side]=dict(scores,mean_cm=100*float(delta.mean()),p90_cm=100*float(np.quantile(delta,.90)))
    for v in attention_stats.values():
        assert v['queries'] and 0<=v['mass']<=v['queries']
        v['mean']=v['mass']/v['queries']
        v['expected']=v['uniform']/v['queries']
    atomic_json(PUB/('calibration-'+name+'.json'),dict(sha=sha,step=step,windows=windows,
                results=result,attention=attention_stats))
    print('complete',step,flush=True)


if __name__=='__main__':
    evaluate(sys.argv[1])
