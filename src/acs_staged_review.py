"""Perception-only reviews use exactly the V1.2 matching and support masks."""
from collections import Counter
from pathlib import Path
import time
import numpy as np
import torch
import cv2
from acs_native_data import ROOT, VIEWS, read, save
from acs_v12 import ACS12
from acs_v12_labels import Stream
from acs_v12_review import encode, map_score, ratio, spatial, tracks, png
from acs_staged import WEB, REF, amp, sensor_batch, protocol

PREVIEW = 'dev-308'


def metrics(c):
    return dict(n=c['n'],available=c['available'],half=c['half'],lanes=c['lanes'],
        lane_f1=ratio(2*c['matches'],c['proposals']+c['lanes']),
        correct=c['correct'],edges=c['edges'],mislinks=c['mislinks'],
        recall=ratio(c['correct'],c['edges']),depth=ratio(c['depth_sum'],c['depth_n']),
        iou=[ratio(c[f'i{k}'],c[f'u{k}']) for k in range(4)],
        future_iou={k:[ratio(c[f'{k}tp{h}'],c[f'{k}un{h}']) for h in range(6)]
                    for k in ('all','static','dynamic')},
        chart_iou={k:ratio(c[k+'i'],c[k+'u']) for k in ('road','boundary','divider')})


def camera_files(clip,f):
    folder=WEB/'cameras'/clip.e['tag']
    folder.mkdir(exist_ok=True,parents=True)
    for name in VIEWS:
        p=folder/f'{f.frame}-{name}.jpg'
        if not p.exists():
            src=Path(clip.e['folder'])/clip.files[f.index][name]
            tmp=p.with_suffix('.part')
            tmp.write_bytes(src.read_bytes())
            tmp.replace(p)


@torch.inference_mode()
def evaluate(net,device,stage,step,interrupt,*,dest,report=None,limit=None,reference=False):
    # Allocate one output per clip. Only publish the full index after all clips pass.
    was_training=net.training
    net.eval()
    dev=read(ROOT/'manifest.json')['dev']
    if limit:
        dev=[next(e for e in dev if e['tag']==PREVIEW)]
    folder=WEB/dest
    folder.mkdir(exist_ok=True,parents=True)
    total=Counter()
    errors=[]
    cv_errors=[]
    clips=[]
    for entry in dev:
        clip=Stream(entry,0)
        state=None
        rows=[]
        for a,b,batch in clip.batches(n=10,learn=False):
            if limit and a>=limit:
                break
            interrupt()
            raw,_,y,ok,labels=sensor_batch(batch,stage)
            with amp(device):
                out=net(raw,state,auxiliary=True)
            state=out['state']
            if stage==3 and not reference:
                valid=ok.all(1).numpy() & out['available'].cpu().numpy()
                from acs_v12 import reference as uniform_motion
                cv=uniform_motion(out['ego']).cpu().double().numpy()
                cv_errors.append(np.linalg.norm(cv-y.numpy(),axis=2)[valid])
                errors.append(np.linalg.norm(out['xy'].cpu().double().numpy()-y.numpy(),axis=2)[valid])
            spatial(total,out,labels,raw)
            maps=labels['maps'].numpy()
            pred=out['chart'].float().cpu().numpy()
            valid=maps[...,0].astype(bool)&labels['valid'][:,0:1].numpy()
            for n,k in enumerate(('road','boundary','divider')):
                pos=pred[...,n]>=0
                truth=maps[...,n+1]>0
                total[k+'i']+=int((pos&truth&valid).sum())
                total[k+'u']+=int(((pos|truth)&valid).sum())
            total.update(n=b-a,available=int(out['available'].sum()))
            images=encode(out)
            for j,f in enumerate(raw[0]):
                if not reference:
                    camera_files(clip,f)
                lanes,links,_=tracks(net,out,j)
                m=Counter()
                map_score(m,lanes,links,labels,j)
                total.update(m)
                valid_lanes=labels['mask'][j]
                truth=labels['centers'][j,valid_lanes].numpy()
                row=dict(frame=f.frame,speed=f.ego[0]*12,live=list(f.live),
                    lanes=lanes.round(3).tolist(),links=links,stats=dict(m),
                    road=png(out['chart'][j,:,0].sigmoid().cpu().numpy()*255),
                    dynamic=png(out['flow'][j,:,0].sigmoid().cpu().numpy()*255),**images[j])
                if not reference:
                    row['truth']=truth.round(3).tolist()
                if stage==3 and not reference:
                    row['trajectory']=out['xy'][j].tolist()
                rows.append(row)
            if report:
                report('dev',dev_frames=total['n'])
        assert len(rows)==(min(limit,entry['n']) if limit else entry['n'])
        clips.append(dict(tag=entry['tag'],n=len(rows)))
        save(folder/(entry['tag']+'.json'),dict(tag=entry['tag'],step=step,stage=stage,rows=rows))
    result=metrics(total)
    if not limit:
        assert result['n']==9598 and len(clips)==43
        assert result['edges']==18930 and result['lanes']==47186
    if errors:
        err=np.concatenate(errors)
        cv=np.concatenate(cv_errors)
        assert err.shape==cv.shape
        result.update(cv_ade=float(cv.mean()),cv_fde=float(cv[:,-1].mean()),complete=len(err),ade=float(err.mean()),fde=float(err[:,-1].mean()),
                      horizons=err.mean(0).tolist())
    save(folder/'index.json',dict(step=step,clips=clips,metrics=result))
    net.train(was_training)
    return result


if __name__=='__main__':
    protocol()
    torch.set_num_threads(12)
    cv2.setNumThreads(1)
    ck=torch.load(REF/'epoch-003.pt',map_location='cpu',weights_only=True)
    assert ck['stats']['epoch']==3 and ck['stats']['n']==9598
    net=ACS12().eval()
    net.load_state_dict(ck['model'])
    stats=evaluate(net,'cpu',3,ck['stats']['steps'],lambda:None,
                   dest='reference',limit=40,reference=True)
    print('V1.2 E3 reference preview',stats)
