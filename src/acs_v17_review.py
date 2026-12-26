"""Paired online predictions. Direction probes use labels only after forward."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from acs_v12_review import associations
from acs_v16 import load_model
from train_acs_v16_full import (FIRST, Stream, read, attach, amp, spatial,
                               tracks, map_score, metrics, WEB, save)

FULL=Path('/full')


def baseline(group):
    assert 1<=group<=4
    return FIRST/'latest.pt' if group==1 else FULL/f'groups/group-{group:03d}.pt'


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
    keep=d<=1.
    assert int(keep.sum())==c['matches']
    angles(c,pred[i[keep]],y[j[keep]],'matched')


def heading(c):
    def result(k):
        n=c[k+'_n']
        return dict(n=n,mae=c[k+'_abs']/n if n else None,
                    bias=c[k+'_signed']/n if n else None,degenerate=c[k+'_degenerate'])
    return {k:result(k) for k in ('fixed','long','matched')}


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
        if labels['valid'][j,0]:
            mask=labels['mask'][j].numpy()
            direction(sc,lanes,fixed[j,mask],labels['centers'][j].numpy()[mask])
        rows.append(dict(tag=tag,frame=f.frame,index=f.index,stats=dict(sc)))
        c.update(sc)
    return rows


@torch.inference_mode()
def paired(ref,net,dev,index,group,report,interrupt,device='cuda',limit=None):
    entries={e['tag']:e for e in dev}
    counts=[Counter(),Counter()]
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
                    del out
                for left,right in zip(*current):
                    rows.append(dict(right,baseline=left['stats']))
                report('evaluate',dev_frames=counts[1]['n'],dev_total=index['quick_n'])
                if limit:
                    break
            if limit:
                break
        results=[]
        for c in counts:
            r=metrics(c)
            r.pop('chart_iou')
            r.update(proposals=c['proposals'],matches=c['matches'],direction=heading(c))
            assert c['n']==len(rows)==(limit or index['quick_n'])
            assert c['fixed_n']+c['fixed_degenerate']==r['lanes']
            results.append(r)
        if not limit:
            prior=read(FIRST/'web/paired-frames.json' if group==1 else FULL/f'web/group-{group:03d}-frames.json')
            assert len(rows)==len(prior)==904
            diff=Counter()
            for p,q in zip(prior,rows):
                assert all(p[k]==q[k] for k in ('tag','frame','index'))
                for name,value in p['V1.6' if group==1 else 'stats'].items():
                    if value!=q['baseline'].get(name,0):
                        diff[name]+=1
            assert all(r['lanes']==4712 and r['edges']==1757 for r in results)
            results[0]['replay_differences']=dict(diff)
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

