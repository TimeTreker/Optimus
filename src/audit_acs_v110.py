"""Frozen 003 vs 004, matched cell transitions and decoder transplants. No optimizer."""
from collections import Counter
import json,time
import torch
import numpy as np
from acs_v19 import load_model
from acs_v110_review import (Review,PREV,ROOT,WEB,read,save,Stream,attach,amp,fresh_points)
from acs_road_metrics import MASK


def record(dest,pred,y):
    h=np.bincount(y*4+pred,minlength=16)
    dest.update({str(i//4)+str(i%4):int(h[i]) for i in range(16)})


def metric(c):
    hit=c['22']
    total=sum(c['2'+str(i)] for i in range(4))
    extra=c['12']+c['32']
    return dict(gt=total,hits=hit,fp=extra,unknown=c['20'],to_free=c['21'],outside=c['23'],
                recall=hit/max(total,1),precision=hit/max(hit+extra,1),iou=hit/max(total+extra,1))


def margin(logits):
    return logits[:,2]-logits[:,[0,1,3]].max(1)


def report_part(store,key,idx,y,p,q,m,n):
    a=store.setdefault(key,Counter())
    v=idx&(y==2)
    a.update(n=int(v.sum()),old=int((v&(p==2)).sum()),new=int((v&(q==2)).sum()),
             lost=int((v&(p==2)&(q!=2)).sum()),gained=int((v&(p!=2)&(q==2)).sum()),
             old_margin=float(m[v].sum()),new_margin=float(n[v].sum()))
    for j in (0,1,3):a['lost_to_'+str(j)]+=int((v&(p==2)&(q==j)).sum())


@torch.inference_mode()
def main(quick=False):
    device="cpu" if quick else "cuda"
    torch.set_num_threads(4)
    manifest=read(ROOT/'manifest.json')
    ix=read(WEB/'groups-10k.json')
    assert manifest['locked']==6
    models=[load_model(PREV/f'groups/group-{g:03d}.pt',True,device)[0] for g in (3,4)]
    entries={e['tag']:e for e in manifest['dev']}
    views=[Review(('verify' if quick else 'ref')+str(g),g) for g in (3,4)]
    swaps={k:Counter() for k in ['333','334','344','433','443','444']}
    parts={}
    frames=[]
    scores=[]
    start=time.monotonic()
    for tag in ix['quick']:
        clip=Stream(entries[tag],0)
        bank=[None,None]
        for a,b,(raw,_,_,_,labels) in clip.batches(n=10,learn=False):
            if (ROOT/'yield-request').exists():raise SystemExit(75)
            attach(entries[tag],raw)
            logits={}
            for i,net in enumerate(models):
                with amp(device):
                    out=net(raw,bank[i],auxiliary=True)
                    bank[i]=out['state']
                    field=out['feature'].view(-1,200,100,128).movedim(-1,1)
                    for k in (0,1):
                        hidden=models[k].spatial(field).movedim(1,-1).reshape(len(raw[0]),20000,64)
                        for z in (0,1):
                            key=f'{3+i}{3+k}{3+z}'
                            if key not in swaps:continue
                            logits[key]=models[z].surface(hidden).float().cpu().numpy()
                views[i].add(out,raw,labels,tag)
                del out,hidden,field
            for j,f in enumerate(raw[0]):
                if not bool(labels['valid'][j,0]):continue
                core=labels['maps'][j,:,0].numpy().astype(bool)
                y=labels['state'][j,0].numpy()
                mask=core&(y>0)
                for key,t in logits.items():record(swaps[key],t[j,mask].argmax(1),y[mask])
                left,right=logits['333'][j],logits['444'][j]
                p,q=left.argmax(1),right.argmax(1)
                m,n=margin(left),margin(right)
                scores.append(np.stack([y,m,n],1)[mask])
                fresh=fresh_points(f)
                tmp={}
                report_part(tmp,'all',mask,y,p,q,m,n)
                frames.append(dict(tag=tag,frame=f.frame,index=f.index,fresh=fresh,**tmp['all']))
                for key,area in [('all',mask),(tag,mask),('lidar' if fresh else 'late',mask),
                              ('road',mask&(labels['maps'][j,:,1].numpy()>0)),('offroad',mask&(labels['maps'][j,:,1].numpy()==0)),
                              ('close',mask&(np.linalg.norm(MASK,axis=1)<12)),('far',mask&(np.linalg.norm(MASK,axis=1)>=12))]:
                    report_part(parts,key,area,y,p,q,m,n)
            if quick:
                assert len(frames)==10 and parts['all']['n']>0
                print('PASS swap',parts['all'],flush=True)
                return
            save(WEB/'audit-progress.json',dict(dev=len(views[0].rows),seconds=time.monotonic()-start))
    for v in views:v.finish()
    all_scores=np.concatenate(scores)
    np.save(ROOT/'audit-margins.npy',all_scores)
    from scipy.stats import rankdata
    def roc_auc_score(gt,z):
        n=gt.sum()
        return (rankdata(z)[gt].sum()-n*(n+1)/2)/(n*(len(z)-n))
    def average_precision_score(gt,z):
        order=np.argsort(-z)
        stop=np.flatnonzero(np.r_[np.diff(z[order])!=0,True])
        tp=gt[order].cumsum()[stop]
        return np.sum(np.diff(np.r_[0,tp])*tp/(stop+1))/gt.sum()
    pr=[]
    for i in (1,2):
        gt=all_scores[:,0]==2
        z=all_scores[:,i]
        cuts=[]
        for threshold in (-1.,-.5,0.,.5,1.):
            pos=z>=threshold
            hit=int((gt&pos).sum())
            cuts.append(dict(threshold=threshold,recall=hit/int(gt.sum()),precision=hit/max(1,int(pos.sum()))))
        pr.append(dict(ap=float(average_precision_score(gt,z)),auc=float(roc_auc_score(gt,z)),cuts=cuts))
    matrix={k:metric(v) for k,v in swaps.items()}
    assert matrix['333']['hits']==26816 and matrix['444']['hits']==23097
    save(WEB/'transitions.json',frames)
    save(WEB/'diagnosis.json',dict(swaps=matrix,parts=parts,pr=pr,valid=len(frames)))
    print('PASS 003 vs 004',matrix,parts['all'],flush=True)


if __name__=='__main__':
    import sys
    main('--quick' in sys.argv)
