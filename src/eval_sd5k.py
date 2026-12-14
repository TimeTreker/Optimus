"""Same-frame, same-base ablations. Only compare stored train clips, never use planner or test sites."""
from collections import Counter
import gzip,json,time,multiprocessing as mp
import numpy as np
import torch
import build_memory5k as b
import sd5k as s
from sd5k import SD,WORK,ROOT,CKPT,read,atomic_json,digest,VARIANTS,OSM
from evaluate_memory5k import load_head,CLASSES,VectorTotals,hits,base_scene,RIG,amp
from memory5k_inputs import weights,KINDS
from sd_temporal_bev import RoadResidual,RoadAwareTemporalBEV,fixed,decode,D,H

MODES=('off','on','only','both','m1','m3','m5','stale','broken','other','swap')
EXPORT=('off','on','only','both','m5','stale','broken')
WINDOWS=(1,10,30,50,100)
def total():return VectorTotals(CLASSES,dict.fromkeys(CLASSES,0.))
def init():
    global base,head
    torch.set_num_threads(1)
    b.start_worker()
    base=load_head()
    head=RoadResidual().eval()
    head.load_state_dict(weights(SD/'roads.pt')['model'])

def accumulate(dest,source):
    for k in CLASSES:dest.counts[k].update(source.counts[k])

@torch.inference_mode()
def clip(c):
    r=torch.from_numpy(np.load(SD/f'roads-{c:02d}.npy'))
    with np.load(WORK/f'train-{c:02d}.npz') as a:
        rows,offsets=a['a'],a['starts']
    stats={m:{w:total() for w in WINDOWS} for m in MODES}
    stop={m:Counter() for m in MODES}
    outputs=[];diffs=Counter()
    for i,direct,graph,prior,corrected,entries,n,x,p in b.causal_frames(c):
        j=i%100
        a,z=offsets[j:j+2]
        assert np.array_equal(rows[a:z,:D+H],x)
        tx=torch.from_numpy(x)
        blank=tx[:n].clone();blank[:,D:]=0
        on=fixed(base,tx);off=fixed(base,blank)
        f={k:r[a:z,t] for t,k in enumerate(VARIANTS)}
        assert torch.equal(head(tx,on,torch.zeros_like(f['both'])),on)
        # Counterfactual. Preserve valid feature statistics but use another candidate's road.
        f['swap']=torch.roll(f['both'],max(1,len(x)//2),0)
        pred={'off':decode(entries[:n],p[:n],off,b.meta['order']),
              'on':decode(entries,p,on,b.meta['order']),
              'only':decode(entries[:n],p[:n],head(blank,off,f['only'][:n]),b.meta['order'])}
        for key in MODES[3:]:
            y=head(tx,on,f[key])
            pred[key]=decode(entries,p,y,b.meta['order'])
            diffs[key]+=int(pred[key]!=pred['on'])
        if j==0:assert pred['off']==pred['on'] and pred['only']==pred['both']
        # Offline targets first touched after all modes have emitted predictions.
        targets,_=b.data.references(i)
        ref={k:[v for v in targets if v['kind']==k] for k in KINDS}
        for m in MODES:
            v=total()
            v.update([pred[m]],[targets])
            for w in WINDOWS:
                if j<w:accumulate(stats[m][w],v)
            paint=[q for q in pred[m] if q['kind']=='stop_line']
            stop[m].update(targets=len(ref['stop_line']),hits=len(hits(paint,ref['stop_line'])),pred=len(paint))
        events=[]
        for k in KINDS:
            if not ref[k]:continue
            matches={m:set(hits([q for q in pred[m] if q['kind']==k],ref[k])) for m in ('on','both')}
            for t in sorted(matches['on']^matches['both']):
                events.append([k,'recovered' if t in matches['both'] else 'regressed',ref[k][t]['points']])
        outputs.append(dict(vectors={m:pred[m] for m in EXPORT},events=events))
    with gzip.open(SD/f'pred-{c:02d}.gz','wt',compresslevel=1) as file:
        json.dump(outputs,file,allow_nan=False,separators=(',',':'))
    return c,stats,stop,diffs

@torch.inference_mode()
def live():
    s.init();b.start_worker()
    torch.set_num_threads(12)
    torch.backends.mha.set_fastpath_enabled(False)
    scene,cuts=base_scene(CKPT)
    scene.to(memory_format=torch.channels_last).eval()
    scene.encoder.image.cpu_bf16=True
    net=RoadAwareTemporalBEV.from_files(scene,CKPT,WORK/'feedback.pt',SD/'roads.pt')
    mem=net.new_stream();old=net.base.new_stream()
    data=b.data
    poses=s.poses(0)
    log=[]
    for i in range(8):
        ids=np.array([i]);inds=np.stack((data.previous[ids],ids),axis=1)
        args=(data.take('rgb',inds),data.take('lidar',inds),data.take('motion',ids),data.take('returns',ids).float())
        with amp('cpu'):
            kw=dict(calibration=scene.encoder.camera_parameters(RIG))
            before=net.base.step(old,b.steps[i],*args,**kw)
            after=net.step(mem,b.steps[i],*args,roads=s.nav.local(*poses[i]) if i!=6 else [],**kw)
        assert before['observation_map'].elements==after['observation_map'].elements
        assert before['corrected_map'].elements==after['corrected_map'].elements
        assert before['map'].lanes==after['map'].lanes
        changed=before['map'].elements!=after['map'].elements
        if i==6:assert not changed
        log.append(dict(frame=i,roads=len(after['prior_map'].roads),history=len(after['prior_map'].elements),changed=changed))
    assert any(x['changed'] for x in log)
    print('raw stream',log,flush=True)
    return log

def evaluate():
    start=time.monotonic()
    training=read(SD/'training.json');ready=read(SD/'ready.json')
    assert training['sha']==digest(SD/'roads.pt') and digest(OSM)==ready['osm']
    assert ready['history_sha']==digest(WORK/'feedback.pt') and digest(ROOT/'samples.json')==ready['meta']['meta']['manifest']
    torch.set_num_threads(1)
    stats={m:{w:total() for w in WINDOWS} for m in MODES}
    stops={m:Counter() for m in MODES}
    changes=Counter();per_clip={}
    with mp.get_context('fork').Pool(10,initializer=init) as pool:
        for j,(c,res,paint,delta) in enumerate(pool.imap_unordered(clip,range(50))):
            changes.update(delta)
            # Do not assign a perfect or a zero F1 to a clip with no labeled objects.
            has_targets=any(v['targets'] for v in res['on'][100].counts.values())
            per_clip[str(c)]={m:res[m][100].report()['macro_f1'] if has_targets else None for m in MODES}
            for m in MODES:
                stops[m].update(paint[m])
                for w in WINDOWS:accumulate(stats[m][w],res[m][w])
            if j%5==4:print('evaluated',j+1,round(time.monotonic()-start,1),flush=True)
    prev=read(WORK/'report.json')['metrics']
    metrics={}
    for m in MODES:
        vectors=stats[m][100].report()
        if m in ('on','off'):
            for k in CLASSES:
                for key in ('matched','targets','predicted'):
                    assert vectors['classes'][k][key]==prev[m]['vectors']['classes'][k][key],(m,k,key)
        windows={str(w):stats[m][w].report()['macro_f1'] for w in WINDOWS}
        present={str(w):sum(int(v['targets']>0) for v in stats[m][w].counts.values()) for w in WINDOWS}
        metrics[m]=dict(vectors=vectors,cold=windows,classes_present=present,stop=stops[m],changed_frames=changes[m])
        print(m,windows,dict(stops[m]),flush=True)
    atomic_json(SD/'scores.json',metrics)
    stream=live()
    atomic_json(SD/'report.json',dict(metrics=metrics,training=training,guard=ready['counts'],
            clip_scores=per_clip,raw_stream=stream,manifest=ready['meta']['meta']['manifest'],
            missing_bit_exact=5000,history_sha=ready['history_sha'],osm=ready['osm']))
