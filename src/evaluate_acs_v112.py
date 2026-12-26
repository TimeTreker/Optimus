"""Same-frame comparison, reporting both the untouched labels and their sparse corrections."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
from pathlib import Path
import json,sys,csv
import numpy as np
import torch,cv2
from acs_v111_review import decode,extra,Stream,WEB,ROOT,save,read
from acs_v110_review import png
from acs_v111_bridge import Bridge
from acs_v112 import load_low,detect,promote,delivered
from motion_acs_v112 import Motion
from labels_acs_v112 import REF,DEST,cloud,current_scan
from train_acs_native_points import native
from lidar_camera_alignment import project
from acs_native_stream import RIG

NAMES=['base','bridge','g1','g2','g3','local','static','moving']


def calc(t,p,examples):
    core=(t&32)>0
    valid=core&((t&3)>0)
    road=(t&4)>0
    edge=(t&8)>0
    known=valid&road
    occ=valid&((t&3)==2)
    free=valid&((t&3)==1)
    q=(p&3)==2
    r=(p&3)==1
    bad=occ&r
    c=Counter(n=int(core.any()),count=int(core.sum()),occ=int(occ.sum()),hit=int((occ&q).sum()),
              bad=int(bad.sum()),fp=int((valid&~occ&q).sum()),unknown=int((core&~valid&q).sum()),
              f_hit=int((free&r).sum()),f_union=int(((free|r)&valid).sum()),
              inside=int((occ&road).sum()),in_hit=int((occ&road&q).sum()),in_bad=int((bad&road).sum()),
              in_fp=int((known&~occ&q).sum()),edge_fp=int((known&~occ&q&edge).sum()))
    for z in examples:
        if not z.get('raised'):continue
        i=z['k']
        for k in ['raised','low' if z['h']<.4 else 'tall']:
            c.update({k:1,k+'_hit':int(q[i]),k+'_bad':int(r[i])})
    return c


def area(t,p):
    core=(t&32)>0
    c={}
    for k,name in [(4,'road'),(8,'edge')]:
        a=((t&k)>0)&core
        b=((p&k)>0)&core
        c.update({name+'_gt':int(a.sum()),name+'_tp':int((a&b).sum()),name+'_union':int((a|b).sum())})
    m=extra(t,p)
    return dict(c,long=m['long'],runs=m['runs'],samples=m['samples'])


def camera(raw,clip,i,cell):
    rt=clip.supervision.transform[i,0]
    rc=np.floor((raw[:,:2]@rt[:2]+rt[2]+20.)/.4).astype(int)
    p=raw[(rc[:,0]==cell//100)&(rc[:,1]==cell%100),:3]
    xy={}
    for name in ['front','rear','left','right']:
        cam=RIG[name]
        u,v,z=[x[0] for x in project(p,cam,[cam['mount']['yaw_deg']])]
        ok=(u>=0)&(u<480)&(v>=0)&(v<270)&(z>0)
        if ok.any():xy[name]=[int(round(u[ok].mean())),int(round(v[ok].mean()))]
    return xy


def compare(task):
    split,entry,ref=task
    tag=entry['tag']
    clip=Stream(entry,0,hold=-1,drop=False)
    records=read(DEST/(tag+'.json'))['rows']
    assert len(records)==len(clip.steps)
    nets=[load_low(ROOT/f'groups/group-{n:03d}.pt') for n in range(1,5)]
    engine=Motion(nets[-1])
    old_bridge=Bridge()
    root=WEB/'frames'/tag
    root.mkdir(parents=True,exist_ok=True)
    rows=[]
    for f,record in zip(clip.steps,records,strict=True):
        i=f.index
        valid=record['valid']
        z=read(ref/tag/f'{i}.json')
        assert z['frame']==f.frame==record['frame'] and record['fresh']==(current_scan(f) is not None)
        p=decode(z['pred'])
        road=(p&4)>0
        old=p&3
        raw=cloud(clip.supervision.files[i]) if record['fresh'] else None
        points=None if raw is None else native(raw)[1]
        local,static,moving,info=engine.update(f,points,road,old)
        bridge,history=old_bridge.update(f,points,road,old)
        initial=[old]*3
        if points is not None and split!='train':
            xyz=delivered(f,points)
            initial=[promote(old,detect(net,xyz),road)[0] for net in nets[:3]]
        pred=dict(zip(NAMES,[old,bridge,*initial,local,static,moving]))
        if split=='train':
            for k in ('g1','g2','g3'):del pred[k]
        # Reference labels are first read below, after all model calls.
        t=decode(z['truth'])
        assert valid==bool((t&32).any())
        y=t.copy()
        cells=record['cells']
        for a in cells:
            k=a['k']
            assert (y[k]&36)==36 and (y[k]&3)==a['old']
            y[k]=(y[k]&252)|a['new']
            if a.get('raised') and not a.get('pixels'):
                if raw is None:raw=cloud(clip.supervision.files[i])
                a['pixels']=camera(raw,clip,i,k)
        assert not ((y^t)&252).any()
        change={}
        scores={}
        for name,states in pred.items():
            assert not ((old==2)&(states!=2)).any()
            diff=np.flatnonzero(old!=states)
            assert (states[diff]==2).all()
            change[name]=diff.tolist()
            mask=(p&252)|states
            assert not ((mask^p)&252).any()
            if not len(diff) and name!='base':
                scores[name]=scores['base']
            else:
                scores[name]=dict(orig=calc(t,mask,cells),fixed=calc(y,mask,cells))
        save(root/f'{i}.json',dict(tag=tag,frame=f.frame,truth=z['truth'],fixed=png(y),base=z['pred'],
                                   change=change,cells=cells,history=info,old_history=history))
        rows.append(dict(tag=tag,index=i,frame=f.frame,split=split,valid=valid,fresh=record['fresh'],
                         area=area(t,p),counts=scores,tracks=len(info.get('tracks',[])),
                         edited=sum(a['old']!=a['new'] for a in cells)))
    return rows


def inputs():
    m=read(ROOT/'manifest.json')
    inputs=[]
    for split,ref in [('quick',REF/'scaled4'),('positive',WEB/'independent'),('train',REF/'training_replay/new')]:
        tags=list(dict.fromkeys(v['tag'] for v in read(ref/'frames.json')))
        for tag in tags:
            e=next(e for e in m['train' if split=='train' else 'dev'] if e['tag']==tag)
            inputs.append((split,e,ref))
    return inputs


def report(rows):
    data={}
    for name in ['quick','positive','train']:
        rr=[r for r in rows if r['split']==name]
        parts=defaultdict(lambda:defaultdict(Counter))
        total=Counter()
        for r in rr:
            total.update(r['area'])
            total.update(edited=r['edited'],tracks=r['tracks'],valid=int(r['valid']))
            for k,b in r['counts'].items():
                for dataset,c in b.items():
                    parts[k][dataset].update(c)
                    parts[k][dataset+('_fresh' if r['fresh'] else '_late')].update(c)
        data[name]=dict(area=total,scores=parts,frames=len(rr))
        print(name,total)
        for k in ('base','bridge','local','static','moving'):
            a=parts[k]['fixed']
            print(k,*(a[i] for i in ('hit','fp','in_hit','in_bad','in_fp','raised_hit','low_hit','low_bad')))
    a=data['quick']
    assert a['area']['long']==28096 and a['area']['valid']==900
    assert a['scores']['base']['orig']['in_bad']==200
    assert a['scores']['base']['fixed']['in_bad']==69
    assert data['positive']['scores']['base']['fixed']['raised']==499
    assert data['positive']['scores']['base']['fixed']['low']==23
    with (WEB/'frames.csv').open('w') as f:
        w=csv.writer(f)
        keys=list(data['positive']['scores']['base']['orig'].keys())
        w.writerow(['split','tag','frame','model','labels','fresh','long','tracks',*keys])
        for r in rows:
            for k,b in r['counts'].items():
                for label,c in b.items():
                    w.writerow([r['split'],r['tag'],r['frame'],k,label,r['fresh'],r['area']['long'],r['tracks'],*[c.get(t,0) for t in keys]])
    save(WEB/'scores.json',data)


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='eval':
        rows=[]
        with ProcessPoolExecutor(max_workers=9) as pool:
            for batch in pool.map(compare,inputs()):
                print(batch[0]['tag'],len(batch))
                rows.extend(batch)
                save(WEB/'eval-progress.json',dict(frames=len(rows)))
        save(ROOT/'metrics.json',rows)
    else:rows=read(ROOT/'metrics.json')
    report(rows)
