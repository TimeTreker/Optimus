"""Read-only post-training diagnosis. Never use the reference to publish lanes."""
from collections import Counter
import sys
import time
import base64
import cv2
import torch
import numpy as np
from acs_v12_labels import Stream, BIN, GH, GW
from acs_v15 import attach, load_model, FIXED, WEB, fixed
from acs_v15_priors import selected
from acs_staged import amp, read, save, protocol
from acs_v12_review import tracks, map_score
from train_acs_v15 import LAST, EXIT, signature


def analyze(net, out, labels, raw, device, totals, group, cache):
    """Measure scores before publication. Conditional geometry is for error attribution only."""
    pred=out['score'].sigmoid()
    B=len(pred)
    heat=pred.reshape(B,GH,GW,BIN).amax(-1).cpu().numpy()
    scores=pred.cpu().numpy()
    chart=out['chart'].float().cpu().numpy()>0
    surface=out['surface'].argmax(-1).cpu().numpy()
    occupied=labels['state'][:,0].numpy()==2
    gt=labels['maps'].numpy()
    valid=gt[...,0]>0
    # Decode all cell/direction outputs before indexing with labels. Keep the
    # traffic evidence independent from all downstream offline diagnostics.
    idx=torch.arange(GH*GW*BIN,device=device)[None].expand(B,-1)
    lines=torch.cat([net.lanes.decode(out['tile'],slots)[0] for slots in idx.split(2048,dim=1)],1)
    slots=labels['slot']
    xy=lines[torch.arange(B,device=device)[:,None],slots.to(device)].cpu().numpy()
    delta=np.linalg.norm(xy-labels['centers'].numpy(),axis=-1).mean(-1)
    for k,name in enumerate(('road','boundary','divider')):
        truth=gt[...,k+1].astype(bool)
        totals[name+'_i']+=int(((truth & chart[...,k])&valid).sum())
        totals[name+'_u']+=int(((truth | chart[...,k])&valid).sum())
    for i,f in enumerate(raw[0]):
        if not labels['valid'][i,0]:
            continue
        prob=scores[i]
        p=slots[i,labels['mask'][i]].numpy()
        pos=prob[p]
        d=delta[i,:len(p)]
        # Offline error attribution at the assigned slots, never fed into the model.
        reference=labels['centers'][i,:len(p)].numpy()
        hypothesis=xy[i,:len(p)]
        tangent=reference[:,7]-reference[:,4]
        unit=tangent/np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1.e-6)
        diff=hypothesis-reference
        longitudinal=(diff*unit[:,None,:]).sum(-1)
        lateral=(diff*unit[:,None,::-1]*np.array([-1.,1.])).sum(-1)
        center=np.linalg.norm(diff[:,5:7].mean(1),axis=-1)
        direction=hypothesis[:,7]-hypothesis[:,4]
        sine=unit[:,0]*direction[:,1]-unit[:,1]*direction[:,0]
        cosine=(unit*direction).sum(-1)
        angle=np.abs(np.degrees(np.arctan2(sine,cosine)))
        gt_length=np.linalg.norm(np.diff(reference,axis=1),axis=-1).sum(1)
        pr_length=np.linalg.norm(np.diff(hypothesis,axis=1),axis=-1).sum(1)
        totals.update(center=float(center.sum()),angle=float(angle.sum()),gt_length=float(gt_length.sum()),
                      pr_length=float(pr_length.sum()),length_mae=float(np.abs(gt_length-pr_length).sum()),
                      along=float(abs(longitudinal).mean(1).sum()),across=float(abs(lateral).mean(1).sum()),
                      middle_close=int((center<=1).sum()),too_short=int((pr_length+2<gt_length).sum()),
                      too_long=int((pr_length>gt_length+2).sum()))
        chosen=pos>=.35
        lanes,links,_=tracks(net,out,i)
        c=Counter()
        map_score(c,lanes,links,labels,i)
        area=valid[i].reshape(GH,2,GW,2).any((1,3)).reshape(-1).repeat(BIN)
        area[p]=True
        negative=area.copy()
        negative[p]=False
        assert len(lanes)==int((prob>=.35).sum())
        totals.update(c)
        totals.update(n=1,issued=len(lanes),with_lane=int(c['proposals']>0),
                      published_positive=int(chosen.sum()),geom_sum=float(d.sum()),
                      positive_sum=float(pos.sum()),geom_close=int((d<=1).sum()),
                      geom_half=int((d<=.5).sum()),close_below=int(((d<=1)&~chosen).sum()),
                      positive_miss=int(((d>1)&chosen).sum()),neg_sum=float(prob[negative].sum()),
                      negatives=int(negative.sum()),neg_published=int((negative&(prob>=.35)).sum()))
        for threshold in (.05,.10,.15,.20,.25,.30,.35):
            key=str(threshold)
            totals['p'+key]+=int((pos>=threshold).sum())
            totals['n'+key]+=int((prob[negative]>=threshold).sum())
        a=(np.clip(heat[i,::-1,::-1],0,1)*255).round().astype('u1')
        def overlap(a,b):
            union=(a|b).sum()
            return float((a&b).sum()/union) if union else None
        detail=dict(occ=overlap(surface[i]==2,occupied[i]),
                    road=overlap(valid[i]&chart[i,:,0],(gt[i,:,1]>0)&valid[i]),
                    distance=float(d.mean()) if len(d) else None)
        group.append(dict(detail=detail,frame=f.frame,score=base64.b64encode(cv2.imencode('.png',a)[1]).decode(),
                          maximum=float(prob.max()),published=len(lanes),stats=dict(c)))
        cache.extend(pos.tolist())


def report(c,positives):
    v=dict(c)
    for k in ('road','boundary','divider'):
        v[k+'_iou']=c[k+'_i']/max(c[k+'_u'],1)
    for k in ('center','angle','gt_length','pr_length','length_mae','along','across'):
        v[k]=v[k]/max(c['lanes'],1)
    v['mean_distance']=c['geom_sum']/max(c['lanes'],1)
    v['mean_positive']=c['positive_sum']/max(c['lanes'],1)
    v['mean_negative']=c['neg_sum']/max(c['negatives'],1)
    v['quantiles']=np.quantile(positives,[.1,.5,.9,.99]).tolist() if positives else []
    return v


@torch.inference_mode()
def run(smoke):
    start=time.monotonic()
    protocol()
    _,dev,ix=selected()
    baseline=fixed()
    device='cpu' if smoke else 'cuda'
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    models={'V1.4':load_model(FIXED,False,device)[0]}
    if not smoke:
        ck=torch.load(LAST,weights_only=True,map_location='cpu')
        assert ck['source']==signature() and ck['progress']['trained']==10000
        assert ck['progress']['steps']==baseline['steps']
        del ck
        base=read(WEB/'comparison.json')
        assert base['tags']==ix['quick']
        models['V1.5']=load_model(LAST,True,device)[0]
    counts={k:Counter() for k in models}
    positives={k:[] for k in models}
    frames={k:0 for k in models}
    samples={}
    for tag in ix['quick']:
        clip=Stream(next(e for e in dev if e['tag']==tag),0)
        history=dict.fromkeys(models)
        tracks_by_model={k:[] for k in models}
        for a,b,batch in clip.batches(n=3 if smoke else 10,learn=False):
            if EXIT.exists():
                raise SystemExit(75)
            raw,_,_,_,labels=batch
            attach(clip.e,raw)
            for version,net in models.items():
                with amp(device):
                    out=net(raw,history[version],auxiliary=True)
                history[version]=out['state']
                analyze(net,out,labels,raw,device,counts[version],tracks_by_model[version],positives[version])
                frames[version]+=len(raw[0])
                del out
            if smoke:
                break
        print(tag,frames,round(time.monotonic()-start,1))
        if smoke:
            break
        samples[tag]={}
        for old,new in zip(*tracks_by_model.values(),strict=True):
            assert old['frame']==new['frame']
            samples[tag][str(old['frame'])]=[old['detail'],new['detail']]
        save(WEB/'pairs'/tag/'scores.json',tracks_by_model)
    result={k:report(c,positives[k]) for k,c in counts.items()}
    if smoke:
        assert counts['V1.4']['n']==3
    else:
        for version,c in counts.items():
            assert frames[version]==904
            for key in ('lanes','edges','half','correct','mislinks'):
                assert c[key]==base['arms'][version][key],(version,key,c[key],base['arms'][version][key])
        save(WEB/'lane-audit.json',dict(versions=result,frames=frames,threshold=.35,samples=samples))
    print(result)


if __name__=='__main__':
    assert sys.argv[1] in ('check_scores','scores')
    run(sys.argv[1]=='check_scores')
