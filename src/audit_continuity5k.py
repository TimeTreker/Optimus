"""Adjacent-frame continuity diagnostic. Never add predictions to the model score."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
import torch
from train_bev_vectors import point_cost
from bev_policy import relative_pose
from prepare_fusion5k import ROOT, ARCH, N, read_rows, read, atomic_json, digest, base_scene
from train_fusion5k import Frames, ALL, chunks
from export_scene_samples import image_uri, vectors

KINDS=('traffic_control_signal','crosswalk')

def transform(items,step):
    dx,dy,yaw=step
    c,s=np.cos(yaw),np.sin(yaw)
    # Coordinates are row vectors. Express old estimates in the current ego frame.
    rotation=np.array([[c,-s],[s,c]])
    return [dict(item,points=((np.asarray(item['points'])-[dx,dy])@rotation).tolist()) for item in items]

def hits(pred,ref):
    # Same score-ordered one-to-one 0.5 m matching as the training metric.
    matched={}
    if not ref or not pred:return matched
    distances=point_cost(pred,ref)
    for i,row in enumerate(distances):
        j=int(row.argmin())
        if row[j]<=.5:
            matched[j]=i
            distances[:,j]=np.inf
    return matched

def audit(data,predictions,refs):
    inventory={row['directory']:row for row in read(ARCH/'inventory.json')['routes']}
    stats={k:Counter() for k in KINDS}
    examples={k:{} for k in KINDS}
    dt=[]
    for start in range(0,N,100):
        folder=Path(data.rows[start]['folder'])
        rows,_=read_rows(folder,inventory[str(folder)]['samples_sha256'],True)
        lookup={r['frame']:r for r in rows}
        for t in range(start+1,start+100):
            a,b=data.rows[t-1:t+1]
            assert a['route']==b['route']
            previous,current=lookup[a['frame']],lookup[b['frame']]
            seconds=current['sim_time_s']-previous['sim_time_s']
            dt.append(seconds)
            motion=relative_pose(previous,current)
            for k in KINDS:
                counts=stats[k]
                before,after=([item for item in f if item['kind']==k] for f in refs[t-1:t+1])
                old,new=([item for item in f if item['kind']==k] for f in predictions[t-1:t+1])
                if not before or not after:continue
                # Association is restricted to unambiguous, spatially stable reference instances.
                cost=point_cost(transform(before,motion),after)
                active=cost<=.25
                pairs=np.argwhere(active&(active.sum(1,keepdims=True)==1)&(active.sum(0,keepdims=True)==1))
                if len(pairs)==0:continue
                prior_hits,now_hits=hits(old,before),hits(new,after)
                past=transform(old,motion)
                error=point_cost(past,after)
                for i,j in pairs:
                    counts['stable_pairs']+=1
                    counts['lost' if i in prior_hits and j not in now_hits else
                           'kept' if i in prior_hits else 'gained' if j in now_hits else 'both_missed']+=1
                    if i not in prior_hits or j in now_hits:continue
                    e=float(error[prior_hits[i],j])
                    close=e<=.5
                    counts['propagated_inside' if close else 'propagated_outside']+=1
                    bucket='inside' if close else 'outside'
                    if bucket in examples[k]:continue
                    # Store the first drop of each type, never filter model outputs by ground truth.
                    def record(row,gt,det):
                        rgb=(folder/row['files']['front']).read_bytes()
                        return dict(frame=row['frame'],rgb=image_uri(rgb,'jpeg'),ref=vectors(gt),pred=vectors(det))
                    examples[k][bucket]=dict(route=a['route'],seconds=round(seconds,4),
                        original=record(a,before,old),current=record(b,after,new),projected=vectors(past),
                        old_target=vectors([before[i]])[0],target=vectors([after[j]])[0],error_m=round(e,4))
    assert len(dt)==4950
    for k,c in stats.items():
        assert c['lost']==c['propagated_inside']+c['propagated_outside']
        print(k,dict(c),flush=True)
    return dict(counts={k:dict(c) for k,c in stats.items()},examples=examples,
                transitions=len(dt),dt_quantiles_s=np.quantile(dt,[0,.5,1]).round(5).tolist())

@torch.inference_mode()
def run():
    assert sys.argv[2]=='cpu'
    torch.set_num_threads(16)
    torch.backends.mha.set_fastpath_enabled(False)
    report=read(ROOT/'fit/progress.json')
    assert (report.get('complete') or len(report['history'])==report['epochs_limit']) and report['frames']==N
    path=ROOT/'fit/best.pt'
    data=Frames('cpu')
    model,cuts=base_scene(path)
    model.to(memory_format=torch.channels_last).eval()
    predictions,refs=[],[]
    for i,idx in enumerate(chunks(ALL,20)):
        out=data.fusion(model,idx,data.batch(idx))['traffic']['vectors']
        predictions.extend(model.traffic.vector.decode({k:out[k].float() for k in KINDS},cuts))
        refs.extend(data.references(j)[0] for j in idx)
        if i%50==0:print('sequential inference',i*20,flush=True)
    matched={}
    for k in KINDS:
        matched[k]=sum(len(hits([x for x in p if x['kind']==k],[x for x in r if x['kind']==k]))
                       for p,r in zip(predictions,refs))
        print('inference hits',k,matched[k],flush=True)
    result=audit(data,predictions,refs)
    result.update(checkpoint_sha256=digest(path),epoch=report['best_epoch'],matches=matched)
    atomic_json(ROOT/'continuity.json',result)

if __name__=='__main__':run()
