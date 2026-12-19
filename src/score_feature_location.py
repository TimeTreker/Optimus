"""Score only complete replays. This program never supplies inputs to estimation."""
import gzip
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path('/runexp')
METHODS = ['v4','odom','feature','road','full']


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p, obj):
    with p.open('x') as f:
        json.dump(obj, f, separators=(',',':'), allow_nan=False)


def compare(a,b,group):
    gain=a-b
    _,idx=np.unique(group,return_inverse=True)
    rng=np.random.default_rng(1712)
    n=np.bincount(idx)
    draw=rng.integers(len(n),size=(5000,len(n)))
    mean=np.bincount(idx,weights=gain)[draw].sum(1)/n[draw].sum(1)
    return dict(mean=float(gain.mean()),interval=np.percentile(mean,[2.5,97.5]).tolist(),
                better=int((gain>.01).sum()),worse=int((gain<-.01).sum()),
                up10=int((gain>.1).sum()),down10=int((gain<-.1).sum()),
                up25=int((gain>.25).sum()),down25=int((gain<-.25).sum()),
                minimum=float(gain.min()),maximum=float(gain.max()))


def evidence(clips):
    splits,labels,cal,raw=[],[],[],[]
    matched=0
    for c in clips:
        tag=c['tag']
        inputs=read('/inputs/'+tag+'.json')
        diag=read(ROOT/'evidence'/(tag+'.json'))
        with gzip.open('/labels/'+tag+'.json.gz') as f:
            rows=json.load(f)['rows']
        field=np.load(ROOT/'evidence'/(tag+'.npy'),mmap_mode='r')
        for msg,d,row,prob in zip(inputs,diag,rows,field,strict=True):
            assert d['frame']==msg['frame']==row['frame']
            direct=row['direct']
            assert len(d['sigma_m'])==len(direct['p'])
            target={(i,j):int(y>0) for i,j,y in direct['edges']}
            assert sorted(target)==list(map(tuple,d['edges']))
            labels.extend(target[k] for k in sorted(target))
            cal.extend(d['calibrated'])
            raw.extend(d['raw'])
            matched+=bool(d['matches'])
            for i,j in enumerate(direct['m']):
                if j<0:
                    continue
                error=np.subtract(direct['p'][i],row['truth']['p'][j])/100.
                splits.append((d['sigma_m'][i],np.linalg.norm(error,axis=1).mean()))
            heat=np.max(prob[:8].astype('f4'),axis=0)
            ids=np.flatnonzero(heat>=.28)
            # Compact display only. No truth or simulation pose in this packet.
            msg['road']=(ids*256+np.rint(255*heat.flat[ids]).astype(int)).tolist()
            msg['q']=d
        save(folder/(tag+'.json'),inputs)
    y=np.asarray(labels)
    x=np.asarray(splits)
    result=dict(n=len(y),confirmed=int(y.sum()),brier_raw=float(np.square(raw-y).mean()),
                brier_calibrated=float(np.square(cal-y).mean()),matches=matched,matched_lanes=len(x),
                predicted_rms=float(np.mean(x[:,0]**2)**.5),actual_rms=float(np.mean(x[:,1]**2)**.5))
    print('quality',result)
    save(folder/'quality.json',result)


def score(name,clips):
    run=ROOT/name
    assert len(read(run/'complete.json'))==4*len(clips)
    dest=folder/name
    dest.mkdir()
    allm={}
    for mode in ('recorded','bias3','blind3','yaw2'):
        cases,paths,counts,elapsed=[],[],[],[]
        errors={k:[] for k in METHODS}
        expanded=0
        for c in clips:
            tag=c['tag']
            fn=mode+'-'+tag+'.json'
            base=read(Path('/previous')/fn)
            trial=read(run/fn)
            refs=read('/references/'+tag+'.json')
            assert c['n']==len(trial)
            show=[]
            gain=[]
            for old,r,ref in zip(base,trial,refs,strict=True):
                assert r['frame']==old['frame']==ref[0] and r['v4']==old['topology']
                paths.append(c['path'])
                counts.append(r['matches'])
                elapsed.append(r['ms'])
                expanded+=r['expanded']
                for k in METHODS:
                    errors[k].append(np.linalg.norm(np.subtract(r[k],ref[1:3])))
                gain.append(errors['v4'][-1]-errors['full'][-1])
                show.append([r['frame'],ref[1:],old['decision'],*[r[k] for k in METHODS],
                             r['matches'],r['correlation'],r['margin'],r['expanded'],old['yaw']])
            save(dest/fn,show)
            cases.append(dict(tag=tag,n=len(show),gain=float(np.mean(gain)),best=[int(np.argmax(gain)),max(gain)],
                              worst=[int(np.argmin(gain)),min(gain)]))
        assert len(paths)==9598 and len(set(paths))==22
        err={m:np.array(x) for m,x in errors.items()}
        metrics={k:dict(mean=float(x.mean()),rmse=float(np.square(x).mean()**.5),
                        p95=float(np.percentile(x,95)),half=int((x<=.5).sum())) for k,x in err.items()}
        delta={k:compare(err['v4'],err[k],paths) for k in METHODS[1:]}
        delta['match_only']=compare(err['odom'],err['feature'],paths)
        delta['vs_road']=compare(err['road'],err['full'],paths)
        allm[mode]=dict(methods=METHODS,cases=cases,gain=delta,metrics=metrics,expanded=expanded,
                         matched=int(np.sum(np.array(counts)>0)),ms=float(np.mean(elapsed)))
        print(name,mode,'mean',[round(metrics[k]['mean'],6) for k in METHODS],delta['full'])
    save(dest/'summary.json',dict(scenarios=allm))


if __name__=='__main__':
    clips=read('/manifest.json')['clips']
    folder=ROOT/sys.argv[1]
    folder.mkdir(exist_ok=True)
    if 'evidence' in sys.argv[2:]:
        evidence(clips)
    for name in sys.argv[2:]:
        if name!='evidence':
            score(name,clips)
