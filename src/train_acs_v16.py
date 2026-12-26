"""Single 10,000-frame comparison. Original shared inputs and V1.5 checkpoint are read-only."""
from collections import Counter,deque
from pathlib import Path
import time
import torch
import json
import sys
from acs_v16 import (ROOT,WEB,CONTROL,FIXED,VERSION,fixed,setup,load_model,attach,digest,inputs)
from acs_staged import protocol,amp,read,save
from acs_v16_loss import weights,update,optimizer
from acs_v15_priors import selected
from acs_v12_loader import parallel
from acs_v12_labels import Stream
from acs_staged_review import camera_files,metrics,map_score,spatial,tracks
from train_acs_native import atomic,restore,serialize
from acs_v16_display import pack,context

LAST=ROOT/'latest.pt'
EXIT=ROOT/'yield-request'


def signature():
    files=['acs_v15.py','acs_v15_priors.py','acs_staged.py','acs_v14.py','train_acs_v16.py',
           'acs_v16.py','acs_v16_loss.py','acs_v16_display.py','review_acs_v15.py',
           'acs_v12_loader.py','acs_v12_labels.py','acs_v12_loss.py','acs_staged_review.py',
           'acs_v15_display.py','calibrate_acs_v15.py','acs_v12_review.py',
           ROOT/'catalog.json',ROOT/'calibration.json',WEB/'pilot.json',WEB/'groups-10k.json']
    return {str(k):digest(Path(k).read_bytes()) for k in files}


def show(s,phase,**kwargs):
    means={k:v/s['num'][k] for k,v in s['sums'].items() if s['num'][k]}
    save(WEB/'live.json',dict(s,phase=phase,updated=time.time(),means=means,**kwargs))


@torch.inference_mode()
def preview(model,ref,dev,step,interrupt):
    entry=next(e for e in dev if e['tag']=='dev-308')
    clip=Stream(entry,0)
    states=[None,None]
    results=[[],[]]
    was=model.training
    model.eval()
    try:
        for a,b,batch in clip.batches(n=10,learn=False):
            if a>=40:
                break
            interrupt()
            raw,_,_,_,labels=batch
            attach(entry,raw)
            for k,net in enumerate((ref,model)):
                if k==0 and (WEB/'reference.json').exists():
                    continue
                with amp('cuda'):
                    out=net(raw,states[k],auxiliary=True)
                states[k]=out['state']
                images=pack(net,out,labels,raw,clip,False)
                if k:
                    for j,(r,f) in enumerate(zip(images,raw[0])):
                        camera_files(clip,f)
                        r.update(speed=f.ego[0]*12,truth=labels['centers'][j,labels['mask'][j]].numpy().round(3).tolist(),
                                 prior=context(f))
                results[k].extend(images)
        for dest,rows,at in zip(('reference','preview'),results,(fixed()['steps'],step)):
            if rows:
                assert len(rows)==40
                save(WEB/(dest+'.json'),dict(tag=entry['tag'],step=at,rows=rows))
    finally:
        model.train(was)


def train():
    protocol()
    inputs()
    tr,dev,index=selected()
    baseline=fixed()
    pilot=read(WEB/'pilot.json')
    assert pilot['source']==digest(Path('acs_v16.py').read_bytes())
    assert pilot['objective']==digest(Path('acs_v16_loss.py').read_bytes())
    assert pilot['manifest']==index['manifest'] and pilot['arch']==VERSION
    assert pilot['loss']==weights(1)
    spec=signature()
    models=setup('cuda')
    net=models[0]
    opt=optimizer(net,'cuda')
    ref,steps,n=load_model(FIXED,False,'cuda')
    assert n==10000
    s=dict(arch=VERSION,epoch=1,stage=1,device='cuda',steps=0,frames=0,trained=0,total=10000,
           slot=0,offset=0,params=pilot['params'],sums={},counts={},num={},curve=[],preview=0,
           groups=dict(scale=0,expert=0),loss_weights=weights(1),control_steps=steps,seconds=0.)
    state=None
    if LAST.exists():
        ck=torch.load(LAST,map_location='cpu',weights_only=True)
        assert spec==ck['source']
        s=ck['progress']
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['rng'])
        torch.cuda.set_rng_state(ck['cuda'])
        state=restore(ck['memory'],'cuda')
        del ck
    assert sum(e['n'] for e in tr[:s['slot']])+s['offset']==s['frames']==s['trained']
    assert bool(s['offset'])==(state is not None)
    def persist():
        atomic(LAST,dict(model=net.state_dict(),progress=s,source=spec,optimizer=opt.state_dict(),
                         rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),memory=serialize(state)))
    def interrupt():
        if EXIT.exists():
            persist()
            show(s,'yield')
            raise SystemExit(75)
    recent=deque(maxlen=64)
    show(s,'train')
    print('TRAIN',s['steps'],s['frames'],s['params'])
    tick=time.monotonic()
    if s['slot']<len(tr):
        for i,clip,a,b,batch,stall in parallel(tr,1,s['slot'],s['offset'],True,workers=3):
            interrupt()
            assert (i,a)==(s['slot'],s['offset']) and tr[i]['sha']==clip.e['sha']
            attach(clip.e,batch[0])
            audit=s['steps'] in (0,1,2,8) or s['steps']%256==0
            state,d=update(models,opt,clip,batch,state,'cuda',1,audit)
            duration=time.monotonic()-tick
            recent.append((b-a,duration,stall))
            s['seconds']+=duration
            cnt,elapsed,wait=map(sum,zip(*recent))
            s['rate']=dict(fps=cnt/elapsed,wait_fraction=wait/elapsed,
                           peak_mib=torch.cuda.max_memory_allocated()//2**20)
            s['frames']+=b-a
            s['trained']=s['frames']
            s['groups'][clip.e['name']]+=b-a
            s.update(last=d,tag=clip.e['tag'],offset=b)
            if b==clip.e['n']:
                state=None
                s.update(slot=i+1,offset=0)
            for k,v in d['counts'].items():
                s['counts'][k]=s['counts'].get(k,0)+v
            if d['loss'] is not None:
                s['steps']+=1
                for k,v in dict(total=d['loss'],**d['terms']).items():
                    s['sums'][k]=s['sums'].get(k,0.)+v
                    s['num'][k]=s['num'].get(k,0)+1
                s['curve']=(s['curve']+[[s['steps'],d['loss'],clip.e['name'],d['terms']]])[-256:]
            step=s['steps']
            if step in (1,4,16,32) or step%128==0:
                persist()
            show(s,'train')
            interrupt()
            if (step in (1,32,128) or step%512==0 or s['frames']==10000) and s['preview']!=step:
                show(s,'sample')
                preview(net,ref,dev,step,interrupt)
                s['preview']=step
                persist()
                print('PREVIEW',step,s['frames'],s['rate'])
                show(s,'train')
            tick=time.monotonic()
    assert s['frames']==10000 and s['groups']==baseline['groups']==dict(scale=7123,expert=2877)
    assert s['steps']==baseline['steps'] and s['slot']==41 and s['offset']==0
    assert all(s['counts'].get(k,0)>0 for k in weights(1))
    if s['preview']!=s['steps']:
        preview(net,ref,dev,s['steps'],interrupt)
        s['preview']=s['steps']
    persist()
    show(s,'evaluate')
    print('TRAINED',s['steps'],s['seconds'])

ARMS=('V1.5','V1.6','no_quality')


@torch.inference_mode()
def compare():
    from review_acs_v15 import analyze,report
    _,dev,ix=selected()
    assert fixed()['trained']==10000
    net,step,n=load_model(LAST,True,'cuda')
    ref,old,m=load_model(FIXED,False,'cuda')
    assert step==old and n==m==10000
    ck=torch.load(LAST,weights_only=True,map_location='cpu')
    assert ck['source']==signature()
    s=ck['progress']
    del ck
    totals={key:Counter() for key in ARMS}
    audit={key:Counter() for key in ARMS[:2]}
    positives={key:[] for key in audit}
    samples={}
    rows=[]
    def add(key,out,model,labels,raw,track):
        c=totals[key]
        spatial(c,out,labels,raw)
        c.update(n=len(raw[0]),available=int(out['available'].sum()))
        for j,f in enumerate(raw[0]):
            lanes,links,_=tracks(model,out,j)
            local=Counter()
            map_score(local,lanes,links,labels,j)
            c.update(local)
            track[j][key]=dict(local)
    for tag in ix['quick']:
        e=next(v for v in dev if v['tag']==tag)
        clip=Stream(e,0)
        review=WEB/'pairs'/tag
        review.mkdir(exist_ok=True,parents=True)
        state=prior=None
        scores={k:[] for k in audit}
        for a,b,batch in clip.batches(n=10,learn=False):
            if EXIT.exists():
                show(s,'yield')
                raise SystemExit(75)
            raw,_,_,_,labels=batch
            attach(e,raw)
            track=[dict(tag=tag,frame=f.frame,index=f.index) for f in raw[0]]
            with amp('cuda'):
                out=ref(raw,prior,auxiliary=True)
                main=net(raw,state,auxiliary=True)
            state,prior=main['state'],out['state']
            for key,model,pred in [('V1.5',ref,out),('V1.6',net,main)]:
                add(key,pred,model,labels,raw,track)
                analyze(model,pred,labels,raw,'cuda',audit[key],scores[key],positives[key])
            plain=dict(main,score=net.lanes.publish(main['tile'],False))
            add('no_quality',plain,net,labels,raw,track)
            left=pack(ref,out,labels,raw,clip,False)
            right=pack(net,main,labels,raw,clip,False)
            assert len(left)==len(right)==len(track)
            for j,(r,f) in enumerate(zip(right,raw[0])):
                assert r['frame']==left[j]['frame']==f.frame
                assert r['stats']==track[j]['V1.6'] and left[j]['stats']==track[j]['V1.5']
                camera_files(clip,f)
                r.update(speed=f.ego[0]*12,prior=context(f),
                         truth=labels['centers'][j,labels['mask'][j]].numpy().round(3).tolist())
                track[j].update(chunk=int(a),within=j)
            save(review/(str(a)+'.json'),dict(base=left,rows=right,step=step,tag=tag))
            del left,right,out,main,plain,pred
            rows.extend(track)
            show(s,'evaluate',dev_frames=len(rows),dev_total=ix['quick_n'])
        samples[tag]={}
        for old_row,new_row in zip(*scores.values(),strict=True):
            assert old_row['frame']==new_row['frame']
            samples[tag][str(old_row['frame'])]=[old_row['detail'],new_row['detail']]
        save(review/'scores.json',scores)
        print('EVALUATION',tag,len(rows))
    result={k:metrics(c) for k,c in totals.items()}
    for k,r in result.items():
        r.pop('chart_iou')
        r.update(proposals=totals[k]['proposals'],matches=totals[k]['matches'])
    assert len(rows)==ix['quick_n']==904 and len({(r['tag'],r['frame']) for r in rows})==904
    assert len({(v['lanes'],v['edges'],v['n']) for v in result.values()})==1
    v15=read(CONTROL/'web/comparison.json')['arms']['V1.5']
    diffs={k:[v15[k],result['V1.5'][k]] for k in ('n','lanes','edges','half','correct','mislinks','lane_f1')
           if v15[k]!=result['V1.5'][k]}
    for k,c in audit.items():
        assert all(c[f]==totals[k][f] for f in ('lanes','proposals','matches','half','edges','correct','mislinks'))
    original=read(CONTROL/'web/paired-frames.json')
    mismatch=sum((r['tag'],r['frame'],r['V1.5'])!=(p['tag'],p['frame'],p['V1.5'])
                 for p,r in zip(original,rows,strict=True))
    if mismatch:
        diffs['frame_counts']=mismatch
    save(WEB/'lane-audit.json',dict(versions={k:report(c,positives[k]) for k,c in audit.items()},
         frames={k:totals[k]['n'] for k in audit},threshold=.35,samples=samples))
    save(WEB/'paired-frames.json',rows)
    save(WEB/'comparison.json',dict(arms=result,n=904,steps=step,frames=10000,tags=ix['quick'],
         control_differences=diffs,seconds=s['seconds']))
    show(s,'done',dev_frames=len(rows),dev_total=len(rows))
    print('DONE',[(k,round(v['lane_f1'],4),v['half'],v['correct']) for k,v in result.items()],diffs)


if __name__=='__main__':
    assert sys.argv[1] in ('cuda','compare')
    if sys.argv[1]=='cuda':
        train()
        torch.cuda.empty_cache()
    compare()
