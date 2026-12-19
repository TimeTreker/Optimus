"""Read-only diagnostic of the internal camera corrections. Never apply estimates to the rig."""
import hashlib
import time
import torch
from bev_policy import CAMERAS
from diagnose_metis_calibration import offset
from metis_inference import load_checkpoint
from metis_joint_data import Clip, Sensors, splits
from score_metis_query import ROOT, PUB, atomic_json


def errors(params,truth):
    diff=params-truth
    angle=(diff[...,3:6].sin().atan2(diff[...,3:6].cos())).abs().rad2deg()
    return torch.cat((100*diff[...,:3].norm(dim=-1,keepdim=True),angle,
                      diff[...,6:7].abs().rad2deg()),-1)


def stats(v):
    return dict(zip(('position_cm','yaw_deg','pitch_deg','roll_deg','fov_deg'),
                    v.reshape(-1,5).mean(0).tolist(),strict=True))


@torch.inference_mode()
def check(key):
    path=ROOT/(key+'.pt')
    with path.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    net,step=load_checkpoint(path)
    assert step==dict(start=54784,query=55040)[key]
    enc=net.scene.encoder
    lift=enc.camera_lift
    hint=lift.calibration_hint
    truth=net.rig.clone()
    inputs={'nominal':truth.clone(),'yaw':enc.camera_parameters(offset()),'mount':enc.camera_parameters(offset(True))}
    dev=splits()[1]
    clips=[next(e for e in dev if e['tag']=='dev-308')]+[e for e in dev if e['tag']!='dev-308'][::6][:7]
    sensor=Sensors()
    examples=[]
    rows={name:[] for name in inputs}
    gates={name:[] for name in inputs}
    for e in clips:
        clip=Clip(e,sensor,inputs_only=True)
        start=94 if e['tag']=='dev-308' else (clip.size-24)//2
        for a in range(start,start+24,8):
            x=clip.batch(a,a+8,'cpu')
            images=x['rgb'][x['back'][:,1]].flatten(0,1).float()/255.
            tokens=lift.image_grid(images,enc.encode_camera_images(images))
            appearance=tokens.flatten(2).transpose(1,2).reshape(8,len(CAMERAS),-1,tokens.shape[1])
            for name,coarse in inputs.items():
                param=coarse.expand(len(appearance),-1,-1)
                adjusted,weight=hint.adjusted(appearance,param)
                assert torch.isfinite(adjusted).all() and torch.isfinite(weight).all()
                rows[name].append(adjusted)
                gates[name].append(weight.squeeze(-1))
                if name=='yaw' and e['tag']=='dev-308' and a<=102<a+8:
                    for j,cam in enumerate(CAMERAS):
                        examples.append(dict(camera=cam,tag=e['tag'],frame=clip.rows[102]['frame'],
                            yaw=[float(x.rad2deg()) for x in (truth[j,3],coarse[j,3],adjusted[102-a,j,3])],
                            hint_weight=float(weight[102-a,j,0])))
        print(key,e['tag'],flush=True)
    result={}
    for name,parts in rows.items():
        raw=inputs[name]
        estimate=torch.cat(parts)
        gate=torch.cat(gates[name])
        assert estimate.shape==(192,4,9)
        before,after=errors(raw,truth),errors(estimate,truth)
        assert (before[:,1]-(0. if name=='nominal' else 1.)).abs().max()<.0001
        assert len(examples)==len(CAMERAS)
        result[name]=dict(before=stats(before),after=stats(after),n=192*4,
                          improved_yaw=int((after[...,1]<before[:,1]).sum()),
                          gate=gate.mean().item(),by_camera={cam:stats(after[:,i]) for i,cam in enumerate(CAMERAS)})
    atomic_json(PUB/('estimates-'+key+'.json'),dict(step=step,sha=digest,frames=192,
                results=result,examples=examples))


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in ('start','query'):
        while not (ROOT/(name+'.pt')).exists():
            time.sleep(15)
        check(name)
