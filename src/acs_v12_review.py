"""Same-frame Town15 V1.1/V1.2 offline evaluation. Labels never enter forward()."""
import base64
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import cv2
import torch
from acs_native_data import ROOT,VIEWS,save,read
from acs_v12_labels import Stream
from acs_v12 import reference
from acs_v12_loss import depth_pairs
from train_acs_native import amp

WEB=ROOT/'web'
REF=Path('/baseline/nav-v1')


def baseline(e,clip):
    with np.load(REF/(e['tag']+'.npz'),allow_pickle=False) as p:
        assert p['route']==e['sha'] and p['sha']==read(WEB/'pilot.json')['baseline']
        assert np.array_equal(p['frame'],[f.frame for f in clip.steps])
        assert np.array_equal(p['new'],[f.goal for f in clip.steps])
        assert np.array_equal(p['target'],clip.labels) and np.array_equal(p['mask'],clip.valid)
        return p['pred'][:,1],p['active']


def tracks(net,out,j):
    prob=out['score'][j].sigmoid()
    idx=torch.where(prob>=.35)[0]
    if not len(idx):
        return np.empty((0,12,2),'f4'),[],[]
    xy,dev,code=net.lanes.decode(out['tile'][j:j+1],idx[None])
    xy,code=xy[0],code[0]
    links=[]
    for i in range(0,len(idx),128):
        gap=torch.cdist(xy[i:i+128,-1],xy[:,0])
        src,dst=torch.where(gap<=4.)
        src=src+i
        good=(src!=dst)&(net.lanes.edges(xy,code,src,dst).sigmoid()>=.5)
        links.extend(torch.stack([src[good],dst[good]],1).tolist())
    return xy.cpu().numpy(),links,dev[0].exp().mean(1).tolist()


def associations(a,b):
    cost=np.linalg.norm(a[:,None]-b[None],axis=-1).mean(-1)
    i,j=linear_sum_assignment(cost)
    return i,j,cost[i,j]


def map_score(counter,lanes,links,labels,j):
    if not labels['valid'][j,0]:
        return
    mask=labels['mask'][j]
    y=labels['centers'][j,mask].numpy()
    known,edge=labels['links'][j,:,:len(y),:len(y)].numpy()
    # Evaluate only the annotated chart. No geographic mask is applied to model output.
    mid=(lanes[:,5]+lanes[:,6])*.5
    core=(mid[:,0]>=-8)&(mid[:,0]<28)&(np.abs(mid[:,1])<16)
    pred=np.where(core)[0]
    a,b,d=associations(lanes[core],y)
    matches=dict(zip(pred[a[d<=1]],b[d<=1]))
    success=wrong=0
    for u,v in links:
        if u in matches and v in matches:
            x,yidx=matches[u],matches[v]
            success+=int(edge[x,yidx])
            wrong+=int(known[x,yidx] and not edge[x,yidx])
    counter.update(lanes=len(y),proposals=len(pred),matches=len(matches),half=int((d<=.5).sum()),
                   edges=int(edge.sum()),correct=success,mislinks=wrong)


def spatial(counter,out,labels,raw):
    good=labels['valid'].numpy()
    state=labels['state'].numpy()
    seen=good[:,0,None]
    pred=out['surface'].argmax(-1).cpu().numpy()
    for k in range(4):
        counter[f'i{k}']+=int(((state[:,0]==k)&(pred==k)&seen).sum())
        counter[f'u{k}']+=int((((state[:,0]==k)|(pred==k))&seen).sum())
    pair=depth_pairs(out,raw)
    if pair is not None:
        z,t,mask=pair
        counter['depth_sum']+=float(((z[:,0]+2.5).clamp(-3,5).exp()-t).abs()[mask].sum())
        counter['depth_n']+=int(mask.sum())
    forecast=out['forecast'][...,:4].argmax(-1).cpu().numpy()
    motion=labels['flow'].numpy()
    for group,region in [('all',seen),('dynamic',motion[...,1]>0),
                         ('static',(motion[...,0]>0)&(motion[...,1]==0))]:
        for h in range(6):
            truth=state[:,h+1]
            valid=good[:,h+1,None]&region&(truth!=0)
            p=forecast[:,h]==2
            counter[f'{group}tp{h}']+=int(((truth==2)&p&valid).sum())
            counter[f'{group}un{h}']+=int((((truth==2)|p)&valid).sum())


def png(mask):
    arr=mask.reshape(200,100)[::-1,::-1].astype('u1')
    return base64.b64encode(cv2.imencode('.png',arr)[1]).decode()


def encode(out):
    shape=out['chart'].sigmoid().cpu().numpy()
    state=out['surface'].argmax(2).cpu().numpy()
    known=out['observed'].cpu().numpy().astype('u1')+out['history'].cpu().numpy().astype('u1')*2
    age=out['confidence'].cpu().numpy()
    future=out['forecast'][...,:4].float().softmax(-1)[...,2].cpu().numpy()
    return [dict(state=png(state[j]*70),sources=png(known[j]*100),freshness=png(age[j]*255),
                 boundary=png(shape[j,:,1]*255),divider=png(shape[j,:,2]*255),
                 future=[png(a*255) for a in future[j]]) for j in range(len(state))]


@torch.inference_mode()
def preview(net,device,step,interrupt):
    entry=next(e for e in read(ROOT/'manifest.json')['dev'] if e['tag']=='dev-308')
    clip=Stream(entry,0,supervise=False)
    old,active=baseline(entry,clip)
    directory=WEB/'cameras'
    directory.mkdir(exist_ok=True)
    net.eval()
    state=None
    rows=[]
    for start in range(0,32,8):
        interrupt()
        raw,_,y,ok,_=clip.window(start,start+8,False)
        with amp(device):
            out=net(raw,state,auxiliary=True)
        state=out['state']
        images=encode(out)
        cv=reference(out['ego']).cpu().tolist()
        for j,f in enumerate(raw[0]):
            for name in VIEWS:
                p=directory/f'{f.frame}-{name}.jpg'
                if not p.exists():
                    p.write_bytes((Path(entry['folder'])/clip.files[f.index][name]).read_bytes())
            lanes,links,sigma=tracks(net,out,j)
            rows.append(dict(frame=f.frame,speed=f.ego[0]*12,mask=ok[j].tolist(),xy=out['xy'][j].tolist(),
                         v11=old[f.index].tolist(),cv=cv[j],target=y[j].tolist(),lanes=lanes.round(3).tolist(),
                         links=links,sigma=sigma,live=list(f.live),**images[j]))
    save(WEB/'sample.json',dict(step=step,tag=entry['tag'],rows=rows))
    net.train()


def ratio(a,b):
    return a/b if b else None


@torch.inference_mode()
def validate(net,device,dev,epoch,report,interrupt):
    net.eval()
    total=Counter()
    parts=[]
    dest=ROOT/f'dev-{epoch:03d}'
    dest.mkdir(exist_ok=True)
    for e in dev:
        clip=Stream(e,0)
        old,old_ok=baseline(e,clip)
        state=None
        scene=[]
        for a,b,(raw,_,y,ok,targets) in clip.batches(n=10,learn=False):
            interrupt()
            with amp(device):
                out=net(raw,state,auxiliary=True)
            state=out['state']
            valid=ok.all(1).numpy()&old_ok[a:b]&out['available'].cpu().numpy()
            pred=np.stack([old[a:b],out['xy'].cpu().numpy(),reference(out['ego']).cpu().numpy(),
                           reference(out['ego'],True).cpu().numpy(),out['vehicle'].cpu().numpy()],1)
            assert np.isfinite(pred).all()
            error=np.linalg.norm(pred.astype('f8')-y.numpy()[:,None],axis=-1)
            parts.append(error[valid])
            scene.append((pred,valid))
            for j in range(b-a):
                lanes,links,_=tracks(net,out,j)
                map_score(total,lanes,links,targets,j)
            spatial(total,out,targets,raw)
            total.update(n=b-a,available=int(out['available'].sum()))
        pred,mask=(np.concatenate(z) for z in zip(*scene))
        np.savez(dest/(e['tag']+'.npz'),pred=pred,valid=mask,frame=[f.frame for f in clip.steps])
        report('dev',dev_frames=total['n'])
    net.train()
    assert total['n']==9598
    errors=np.concatenate(parts)
    assert len(errors)>0
    metrics={}
    for key,values in zip(('v11','v12','cv','turn','vehicle'),errors.transpose(1,0,2)):
        metrics[key]=dict(ade=float(values.mean()),fde=float(values[:,-1].mean()),
                         p90=float(np.percentile(values.mean(1),90)),horizons=values.mean(0).tolist())
    if len(errors)==8265:
        assert abs(metrics['v11']['ade']-.7048816355)<1e-5
    return dict(n=total['n'],available=total['available'],complete=len(errors),**metrics['v12'],
        comparison=metrics,half=total['half'],lanes=total['lanes'],correct=total['correct'],edges=total['edges'],
        lane_f1=ratio(2*total['matches'],total['proposals']+total['lanes']),
        recall=ratio(total['correct'],total['edges']),mislinks=total['mislinks'],
        depth=ratio(total['depth_sum'],total['depth_n']),
        iou=[ratio(total[f'i{k}'],total[f'u{k}']) for k in range(4)],
        future_iou={k:[ratio(total[f'{k}tp{h}'],total[f'{k}un{h}']) for h in range(6)]
                    for k in ('all','static','dynamic')})
