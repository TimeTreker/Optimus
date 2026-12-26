"""Frozen paired replay of V1.14/16/17 and thirteen late-read variants."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,sys,time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np,cv2,torch
from acs_v130 import Independent,decide,VERSIONS,NAMES
from train_acs_v130 import identity,SNAP,read,save,WEB,ROOT,CACHE,cache,digest
from evaluate_acs_v117 import decode,png,zones,regions
from evaluate_acs_v112 import calc
from prepare_acs_v130 import OLD

MODELS=['v14','v16','v17']+['v'+str(i) for i in VERSIONS]
BASE=['frozen','previous','trial']
FIXED='n count road_gt road_tp road_union edge_hit edge_gt edge_pred edge_valid long samples'.split()
VARIABLE='occ hit fp bad unknown f_hit f_union inside in_hit in_fp in_bad raised raised_hit raised_bad low low_hit low_bad far_fp far_tp'.split()


def checkpoint(path):
    ck=torch.load(path,weights_only=True,map_location='cpu')
    assert ck['identity']==identity()
    net=Independent().eval()
    net.load_state_dict(ck['net'])
    return net,ck['row']


def adapt(d,k,x,net):
    assert not len(k) or not d['fresh']
    base={n:decode(d['masks'][src])&31 for n,src in zip(MODELS,BASE)}
    v=base['v17']
    masks=dict(base)
    meta=[]
    probes={}
    if len(k):
        with torch.no_grad():scores=net(torch.from_numpy(x)).sigmoid().numpy()
        states=decide(v,k,x,scores)
        for n,state in zip(MODELS[3:],states):
            y=v.copy()
            y[k]=(v[k]&252)|state
            assert not ((y^v)&28).any() and not (((y&3)==1)&((v&3)!=1)).any()
            assert not (((v&3)==2)&((y&3)!=2)).any()
            masks[n]=y
        seq=x[:,:50].reshape(-1,5,10)
        for name,a in [('same',seq[:,:,1].sum(1)*51),('near',(seq[:,:,8]>0).sum(1)*51),
                       ('p',scores[-1,:,0]*254+1),('clear',scores[-1,:,1]*254+1),
                       ('camera',x[:,50]*255)]:
            grid=np.zeros(20000,'u1');grid[k]=np.rint(a).clip(0,255)
            probes[name]=png(grid)
        for j in np.flatnonzero(states[-1]!=(v[k]&3)):
            meta.append([int(k[j]),int(v[k[j]]&3),int(states[-1,j]),round(float(scores[-1,j,0]),4),
                         round(float(scores[-1,j,1]),4),int(seq[j,:,1].sum()),int((seq[j,:,8]>0).sum()),
                         int(x[j,50]),int(x[j,55]),int(seq[j,:,9].sum())])
    else:
        for n in MODELS[3:]:masks[n]=v
    # Only scoring sees this frame's labels and semantic masks.
    t=decode(d['fixed'])
    region=zones(t)
    known=((t&32)>0)&((t&3)>0)
    outcome={k:d[k] for k in ('tag','index','frame','path','split','valid','fresh','fixed','cells')}
    if 'cams' in d:outcome['cams']=d['cams']
    outcome.update(masks={},scores={},evidence=meta,probes=probes)
    for name,mask in masks.items():
        old=d['scores'][dict(zip(MODELS,BASE)).get(name,'trial')]
        c={q:old.get(q,0) for q in FIXED+VARIABLE}
        if name not in MODELS[:3] and len(k):
            new=calc(t,mask,d['cells'])
            new.update(regions(t,mask,region))
            c.update({q:new.get(q,0) for q in VARIABLE})
        delta=(mask^v)&3
        c.update(changed=int((delta!=0).sum()),abstain=int((known&(delta!=0)&((mask&3)==0)).sum()) if name not in MODELS[:3] else 0)
        outcome['scores'][name]=c
        if name in MODELS[:3] or c['changed']:outcome['masks'][name]=png(mask)
    outcome['heights']={n:d['heights'][k] for n,k in zip(MODELS,BASE)}
    outcome['conflicts']={n:d['conflicts'][k] for n,k in zip(MODELS,BASE)}
    return outcome


def process(args):
    group,info=args
    tag=info['tag'];split=info['split']
    net,row=checkpoint(SNAP/f'group-{group:03d}.pt')
    assert row['frames']==group*10000 and info['group']==0
    data=cache(info)
    source=(WEB if split=='blind' else OLD)/split/tag
    folder=WEB/'review'/f'g{group}'/tag
    folder.mkdir(exist_ok=True,parents=True)
    frames=[];trace=[]
    for i,frame in enumerate(data['frame']):
        d=read(source/f'{i}.json')
        assert d['frame']==frame and d['tag']==tag and d['fresh']!=data['late'][i]
        a,b=data['offsets'][i:i+2]
        x=data['x'][a:b].astype('f4')
        k=data['key'][a:b].astype(int)
        out=adapt(d,k,x,net)
        if not d['fresh']:
            mask=decode(out['masks']['v17'])
            fields=[decode(out['masks'][n]) if n in out['masks'] else mask for n in MODELS]
            for z in d['cells']:
                if z.get('raised'):
                    key=z['k']
                    trace.append(dict(tag=tag,index=i,frame=int(frame),key=key,height=z['h'],
                                      **{n:int(f[key]&3) for n,f in zip(MODELS,fields)}))
        save(folder/f'{i}.json',out)
        frames.append({k:out[k] for k in ('tag','index','frame','path','split','valid','fresh','scores')})
    save(folder/'frames.json',frames)
    save(folder/'trace.json',trace)
    return tag


def rates(c):
    def div(a,b):return a/b if b else None
    return dict(iou=div(c['hit'],c['occ']+c['fp']),recall=div(c['hit'],c['occ']),
                precision=div(c['hit'],c['hit']+c['fp']),free=div(c['f_hit'],c['f_union']),
                edge=div(c['edge_hit'],c['edge_gt']),road=div(c['road_tp'],c['road_union']),
                raised=div(c['raised_hit'],c['raised']),free_rate=div(c['raised_bad'],c['raised']))


def summarize(folder,tags,name):
    groups=defaultdict(lambda:defaultdict(Counter))
    trace=[]
    clips=[];paths=set();cases={}
    def select(key,delta,metric,x,y,focus):
        if delta>0 and (key not in cases or cases[key]['delta']<delta):
            cases[key]=dict(tag=tag,frame=r['frame'],index=r['index'],delta=delta,metric=metric,x=x,y=y,focus=focus)
    with (folder/(name+'.csv')).open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['tag','index','frame','path','fresh','model',*FIXED,*VARIABLE,'changed','abstain'])
        for tag in tags:
            rr=read(folder/tag/'frames.json')
            trace.extend(read(folder/tag/'trace.json'))
            path=str(rr[0]['path']);paths.add(path)
            clips.append(dict(tag=tag,path=path,split=rr[0]['split'],n=len(rr)))
            for r in rr:
                if not r['valid']:continue
                a,b=r['scores']['v17'],r['scores']['v30']
                for n,c in r['scores'].items():
                    if n not in MODELS[:3]:
                        assert c['hit']>=a['hit'] and c['bad']<=a['bad'] and c['long']==a['long']
                        if r['fresh']:assert c==a
                    for key in ['all','fresh' if r['fresh'] else 'late','path-'+path]:
                        groups[key][n].update(c)
                    writer.writerow([tag,r['index'],r['frame'],path,int(r['fresh']),n,*[c[k] for k in FIXED+VARIABLE],c['changed'],c['abstain']])
                if r['fresh']:continue
                for key,m,sign,focus in [('rescue','raised_hit',1,'inside'),('risk','raised_bad',-1,'inside'),
                    ('false','fp',1,'occ'),('road_false','in_fp',1,'inside'),('gain','hit',1,'occ'),
                    ('miss','raised_bad',1,'inside'),('gap','abstain',1,'free')]:
                    select(key,(b[m] if key=='miss' else sign*(b[m]-a[m])),m,a[m],b[m],focus)
                x,y=rates(a)['iou'],rates(b)['iou']
                if x is not None and y is not None:select('loss',x-y,'iou',x,y,'occ')
    stats={}
    for n in MODELS:
        x=[(rates(groups['path-'+p][n])['iou']-rates(groups['path-'+p]['v17'])['iou']) for p in sorted(paths)]
        ci=np.percentile(np.random.default_rng(130).choice(x,(5000,len(x))).mean(1),[2.5,97.5]).tolist() if len(x)>=5 else None
        stats[n]=dict(delta=float(np.mean(x)),better=sum(v>0 for v in x),worse=sum(v<0 for v in x),interval=ci)
    if name=='validation':
        old=[r for r in trace if r['v17']!=2]
        audit=read(WEB/'audit/report.json')['rows']
        assert {(r['tag'],r['frame'],r['key']) for r in audit}=={(r['tag'],r['frame'],r['key']) for r in old}
        assert len(trace)==125 and len(old)==42
    save(folder/(name+'-trace.json'),trace)
    out=dict(groups=groups,paths=sorted(paths),paired=stats,clips=clips,cases=cases,
             rates={n:rates(c) for n,c in groups['all'].items()})
    save(folder/(name+'.json'),out)
    print(name,[(n,c['hit'],c['fp'],c['raised_hit'],c['raised_bad'],c['in_fp']) for n,c in groups['all'].items()],flush=True)
    return out


def main(mode):
    torch.set_num_threads(1);cv2.setNumThreads(1)
    idx=read(CACHE/'index.json')
    live=read(WEB/'live.json')
    assert live['trained']==40000
    root=WEB/'review';root.mkdir(exist_ok=True)
    sources=['acs_v130.py','history_acs_v130.py',str(SNAP/'group-004.pt'),str(ROOT/'holdout/lock.json')]
    policy={k:digest(Path(k).read_bytes()) for k in sources}
    if (root/'freeze.json').exists():assert policy==read(root/'freeze.json')
    else:save(root/'freeze.json',policy)
    with ProcessPoolExecutor(max_workers=12,mp_context=get_context('fork')) as pool:
        for g,split in ([(1,'quick'),(2,'quick'),(3,'quick'),(4,'quick'),(4,'g4'),(4,'validation')] if mode=='known' else [(4,'blind')]):
            folder=root/f'g{g}'
            jobs=[(g,r) for t,r in idx['items'].items() if (r['split']==split or
                  (split=='quick' and t in read(WEB/'groups-10k.json')['quick']))]
            if split=='g4':jobs=[j for j in jobs if not (folder/j[1]['tag']/'frames.json').exists()]
            for i,tag in enumerate(pool.map(process,jobs)):
                save(WEB/'progress.json',dict(phase='evaluate',stage=split,group=g,n=i+1,count=len(jobs),tag=tag))
            tags=[t for t,r in idx['items'].items() if r['split']==split] if split=='g4' else [j[1]['tag'] for j in jobs]
            summarize(folder,tags,split)
    save(WEB/'progress.json',dict(phase='done' if mode=='blind' else 'known',stage=mode))


if __name__=='__main__':main(sys.argv[1])
