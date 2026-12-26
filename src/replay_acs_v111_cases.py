"""Paired, fully chronological replay of the 11 training clips with local raised returns.
The association with the offline audit runs after both model predictions.
"""
from collections import Counter,defaultdict
from pathlib import Path
import shutil
import torch
import cv2
from acs_v111_review import WEB,ROOT,read,save,Stream,amp,attach,extra
from acs_v110_review import masks,native_metrics,fresh_points,summarize
from calibrate_acs_v111 import adjusted
from acs_native_stream import VIEWS

DEST=WEB/'training_replay'


@torch.no_grad()
def measure(net,head,scale,quick=False):
    shots=read(WEB/'train-cases.json')
    train={e['tag']:e for e in read(ROOT/'manifest.json')['train']}
    assert len(shots['clips'])==11 and shots['totals']['raised']==1036
    results=[defaultdict(Counter),defaultdict(Counter)]
    records=[[],[]]
    totals=defaultdict(Counter)
    examples=[]
    dest=WEB/'train_smoke' if quick else DEST
    count=0
    for item in shots['clips']:
        tag=item['tag']
        e=train[tag]
        by_frame=defaultdict(list)
        for v in item['rows']:by_frame[v['index']].append(v)
        clip=Stream(e,0,hold=-1,drop=False)
        state=None
        for _,_,(raw,_,_,_,labels) in clip.batches(n=3 if quick else 10,learn=False):
            if (ROOT/'yield-request').exists():raise SystemExit(75)
            attach(e,raw)
            with amp('cpu' if quick else 'cuda'):
                base=net(raw,state)
                state=base['state']
                proposal=head(base)
                a=base['chart'][...,1]
                proposal['chart'][...,1]=adjusted(a,proposal['chart'][...,1],scale)
            pred=[((out['chart']>=0).cpu().numpy(),out['surface'].argmax(-1).byte().cpu().numpy()) for out in (base,proposal)]
            del base,proposal
            for j,f in enumerate(raw[0]):
                count+=1
                i=f.index
                y=labels['state'][j,0].numpy()
                maps=labels['maps'][j].numpy()
                valid=bool(labels['valid'][j,0])
                core=maps[:,0].astype(bool)&valid
                t=y+4*maps[:,1]+8*maps[:,2]+32*core
                truth=masks(core,maps[:,1:].astype(bool),y)
                seed=dict(tag=tag,index=i,frame=f.frame,valid=valid,fresh=fresh_points(f))
                assert (pred[0][0][j,:,0]==pred[1][0][j,:,0]).all()
                if by_frame[i]:
                    row=Counter()
                    for v in by_frame[i]:
                        k=v['k']
                        assert v['fresh']==seed['fresh'] and v['frame']==f.frame and core[k] and maps[k,1] and y[k]==2
                        new=int(pred[1][1][j,k])
                        old=int(pred[0][1][j,k])
                        c=Counter(n=1,old_hit=int(old==2),new_hit=int(new==2),
                                old_bad=int(old==1),new_bad=int(new==1))
                        row.update(c)
                        for name in ('all',tag,'front' if v['x']>=0 else 'rear','fresh' if seed['fresh'] else 'late'):
                            totals[name].update(c)
                        v.update(before=old,after=new)
                    examples.append(dict(**seed,**row,delta=row['new_hit']-row['old_hit'],cells=by_frame[i]))
                for n,(x,z) in enumerate(pred):
                    path=dest/('old' if n==0 else 'new')/tag
                    path.mkdir(parents=True,exist_ok=True)
                    c,d={},{}
                    if valid:
                        c=native_metrics(x[j],z[j],maps,y)
                        d=extra(t,z[j]+4*x[j,:,0]+8*x[j,:,1])
                        for name in ('overall',tag):
                            results[n][name].update(c)
                            if n==1:totals[name].update(road_fp_new=d['road_fp'])
                            else:totals[name].update(road_fp_old=d['road_fp'])
                    records[n].append(dict(seed,counts=dict(c),spatial=dict(d)))
                    save(path/f'{i}.json',dict(frame=f.frame,truth=truth,pred=masks(core,x[j],z[j])))
                folder=dest/'cameras'/tag
                folder.mkdir(parents=True,exist_ok=True)
                for view in VIEWS:
                    shutil.copyfile(Path(e['folder'])/clip.files[i][view],folder/f'{f.frame}-{view}.jpg')
            if quick:
                print('PASS paired training case',len(records[0]),len(records[1]),flush=True)
                return
            save(WEB/'case-progress.json',dict(frames=count,tag=tag))
        print('CASE',tag,dict(totals[tag]),flush=True)
    assert totals['all']['n']==1036
    for n,name in enumerate(('old','new')):
        save(dest/name/'frames.json',records[n])
        save(dest/name/'complete.json',dict(results={k:summarize(v) for k,v in results[n].items()}))
    body=dict(total=count,tags=[e['tag'] for e in shots['clips']],counts=dict(totals),examples=examples)
    save(dest/'summary.json',body)
    print('CASES DONE',count,dict(totals['all']),flush=True)


if __name__=='__main__':
    torch.set_num_threads(5)
    cv2.setNumThreads(1)
    from acs_v111 import load_model
    net,head,_=load_model(ROOT/'groups/group-001.pt')
    measure(net,head,1.,True)
