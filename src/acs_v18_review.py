"""Paired online predictions. Direction probes use labels only after forward."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from acs_v12_review import associations
from acs_v16 import load_model
from train_acs_v16_full import (FIRST, Stream, read, attach, amp, spatial,
                               tracks, map_score, metrics, WEB, save)

from acs_v16_display import pack,context
from acs_staged_review import camera_files
from acs_v18 import Field18
FULL=Path('/v17')


def baseline(group):
    assert 1<=group<=4
    return FULL/f'groups/group-{group:03d}.pt'


def angles(c,pred,gt,key='fixed'):
    u=gt[:,-1].astype(np.float64)-gt[:,0]
    v=pred[:,-1].astype(np.float64)-pred[:,0]
    ok=(np.linalg.norm(u,axis=1)>1.e-6)&(np.linalg.norm(v,axis=1)>1.e-6)
    theta=np.degrees(np.arctan2(u[:,0]*v[:,1]-u[:,1]*v[:,0],(u*v).sum(-1)))[ok]
    assert np.isfinite(theta).all()
    c[key+'_n']+=len(theta)
    c[key+'_degenerate']+=int((~ok).sum())
    c[key+'_abs']+=float(np.abs(theta).sum())
    c[key+'_signed']+=float(theta.sum())


def direction(c,lanes,fixed,y):
    angles(c,fixed,y)
    long=np.linalg.norm(np.diff(y,axis=1),axis=2).sum(1)>=30
    angles(c,fixed[long],y[long],'long')
    mid=(lanes[:,5]+lanes[:,6])*.5
    pred=lanes[(mid[:,0]>=-8)&(mid[:,0]<28)&(np.abs(mid[:,1])<16)]
    i,j,d=associations(pred,y)
    length=np.linalg.norm(np.diff(y,axis=1),axis=2).sum(1)
    vec=y[:,-1]-y[:,0]
    rel=y-y[:,:1]
    sag=np.abs(rel[:,:,0]*vec[:,None,1]-rel[:,:,1]*vec[:,None,0]).max(1)/np.maximum(.01,np.linalg.norm(vec,axis=1))
    for cat,select in [('short',length<8.),('bend',sag>.45),('long',long)]:
        c[cat+'_gt']=int(select.sum())
        c[cat+'_half']=int(select[j[d<=.5]].sum())
        c[cat+'_matches']=int(select[j[d<=1.]].sum())
        c[cat+'_error']=float(np.linalg.norm(fixed[select]-y[select],axis=-1).mean(-1).sum())
    if len(pred) and len(y):
        costs=np.linalg.norm(pred[:,None]-y[None],axis=-1).mean(-1)
        close=np.min(costs,axis=1)<=1.
        nearest=costs.argmin(1)[close]
        c['duplicates']=len(nearest)-len(set(nearest))
    keep=d<=1.
    assert int(keep.sum())==c['matches']
    angles(c,pred[i[keep]],y[j[keep]],'matched')
    return j[d<=.5].tolist()


def heading(c):
    def result(k):
        n=c[k+'_n']
        return dict(n=n,mae=c[k+'_abs']/n if n else None,
                    bias=c[k+'_signed']/n if n else None,degenerate=c[k+'_degenerate'])
    return {k:result(k) for k in ('fixed','long','matched')}


def subsets(c):
    result=dict(duplicates=c['duplicates'])
    for cat in ('short','bend','long'):
        n=c[cat+'_gt']
        result[cat]=dict(n=n,half=c[cat+'_half'],matches=c[cat+'_matches'],
                         error=c[cat+'_error']/n if n else None)
    return result


def display(net,out,labels,raw,clip,with_camera=False):
    rows=pack(net,out,labels,raw,clip,with_camera)
    if isinstance(net.lanes,Field18):
        for i,row in enumerate(rows):
            ids=torch.where(out['score'][i].sigmoid()>=.35)[0]
            if len(ids):
                _,r=net.lanes.refine(out['tile'][i:i+1],ids[None])
                row.update(rank=r['presence'][0].sigmoid().tolist(),fit=r['quality'][0].sigmoid().tolist())
    return rows


def capture(net,out,labels,raw,clip,group,k):
    folder=WEB/'cases'/str(group)/clip.e['tag']
    folder.mkdir(exist_ok=True,parents=True)
    images=display(net,out,labels,raw,clip)
    for j,(r,f) in enumerate(zip(images,raw[0])):
        if k:
            camera_files(clip,f)
            r.update(speed=f.ego[0]*12,truth=labels['centers'][j,labels['mask'][j]].numpy().round(3).tolist(),
                     prior=context(f))
        save(folder/f'{k}-{f.index}.json',r)


def score(net,out,labels,raw,tag,c):
    spatial(c,out,labels,raw)
    c.update(n=len(raw[0]),available=int(out['available'].sum()))
    # Diagnostic query at each labelled slot. Does not change published predictions.
    fixed=net.lanes.geometry(out['tile'],labels['slot'].to(out['tile'].device))['xy'].cpu().numpy()
    rows=[]
    for j,f in enumerate(raw[0]):
        lanes,links,_=tracks(net,out,j)
        sc=Counter()
        map_score(sc,lanes,links,labels,j)
        hit=[]
        if labels['valid'][j,0]:
            mask=labels['mask'][j].numpy()
            hit=direction(sc,lanes,fixed[j,mask],labels['centers'][j].numpy()[mask])
        rows.append(dict(tag=tag,frame=f.frame,index=f.index,stats=dict(sc),hit=hit))
        c.update(sc)
    return rows


@torch.inference_mode()
def paired(ref,net,dev,index,group,report,interrupt,device='cuda',limit=None):
    entries={e['tag']:e for e in dev}
    counts=[Counter(),Counter()]
    ablations=[Counter(),Counter()]
    rows=[]
    was=net.training
    net.eval()
    ref.eval()
    try:
        for tag in index['quick']:
            e=entries[tag]
            clip=Stream(e,0)
            state=[None,None]
            for a,b,batch in clip.batches(n=limit or 10,learn=False):
                interrupt()
                raw,_,_,_,labels=batch
                attach(e,raw)
                current=[]
                for k,model in enumerate((ref,net)):
                    with amp(device):
                        out=model(raw,state[k],auxiliary=True)
                    state[k]=out['state']
                    current.append(score(model,out,labels,raw,tag,counts[k]))
                    if k==1 and isinstance(model.lanes,Field18):
                        original=model.lanes.publish(out['tile'])
                        scored,_=model.lanes.proposals(out['tile'],original)
                        for counter,scores in zip(ablations,(original,scored)):
                            for j in range(len(raw[0])):
                                lanes,links,_=tracks(model,dict(out,score=scores),j)
                                map_score(counter,lanes,links,labels,j)
                    if not limit and ((tag=='dev-212' and a<150) or (tag=='dev-691' and a<20)):
                        capture(model,out,labels,raw,clip,group,k)
                    del out
                for left,right in zip(*current):
                    rows.append(dict(right,baseline=left['stats'],baseline_hit=left['hit']))
                report('evaluate',dev_frames=counts[1]['n'],dev_total=index['quick_n'])
                if limit:
                    break
            if limit:
                break
        results=[]
        for c in counts:
            r=metrics(c)
            r.pop('chart_iou')
            r.update(sets=subsets(c),proposals=c['proposals'],matches=c['matches'],direction=heading(c))
            assert c['n']==len(rows)==(limit or index['quick_n'])
            assert c['fixed_n']+c['fixed_degenerate']==r['lanes']
            results.append(r)
        if not limit:
            prior=read(FULL/f'web/group-{group:03d}-frames.json')
            assert len(rows)==len(prior)==904
            diff=Counter()
            for p,q in zip(prior,rows):
                assert all(p[k]==q[k] for k in ('tag','frame','index'))
                for name in ('lanes','matches','proposals','half','edges','correct','mislinks'):
                    value=p['stats'].get(name,0)
                    if value!=q['baseline'].get(name,0):
                        diff[name]+=1
            assert all(r['lanes']==4712 and r['edges']==1757 for r in results)
            results[0]['replay_differences']=dict(diff)
            results[1]['stages']=[dict(matches=q['matches'],half=q['half'],proposals=q['proposals'],
               f1=2*q['matches']/max(1,q['lanes']+q['proposals'])) for q in ablations]
            save(WEB/f'group-{group:03d}-frames.json',rows)
        return results
    finally:
        net.train(was)


def reference(group,device='cuda'):
    # Loading an evaluation model must not advance training RNG.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device=='cuda' else []):
        model,step,n=load_model(baseline(group),True,device)
    assert n==10000*group
    return model,step


