"""Census of the source archive, actual previous optimization windows and evaluation support."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from acs_native_data import read,load,targets,times_of,ROOT
from route_acs_v153 import atomic

OUT=Path('/out57')
WEB=OUT/'web'


def counts(v,y,valid):
    good=valid[:,1]
    still=v<.05
    low=v<.45
    forward=y[:,1,0]
    start=low & good & (forward>=.5)
    stopped=low & good & (abs(forward)<.1)
    def length(mask):
        p=np.arange(len(v))+1
        return p-np.maximum.accumulate(np.where(mask,0,p))
    span=length(still)
    return dict(n=len(v),low=int(low.sum()),still=int(still.sum()),low_valid=int((low&good).sum()),
                longest=int(span.max()),sustained=int((span>=10).sum()),sustained_clips=int(span.max()>=10),
                stopped=int(stopped.sum()),launch=int(start.sum()),after_wait=int((start&(span>=10)).sum()),
                slow=int(((v>=.45)&(v<2.)).sum()),cruise=int((v>=2.).sum()),
                brake=int(((v>=.45)&good&(forward<v*.55)).sum()),full=int(valid.all(1).sum()))


def describe(rows,indices=None):
    times=times_of(rows)
    assert (np.diff(times)>0).all()
    y,valid=targets(rows,times)
    v=np.array([r['vehicle']['speed_mps'] for r in rows])
    if indices is not None or np.any(np.diff(times)>150000):
        if indices is None:
            indices=np.arange(len(times))
        # Only count observed contiguous subsequences, not the omitted gaps.
        a=np.unique(indices)
        spans=np.split(a,np.where((np.diff(a)>1)|(np.diff(times[a])>150000))[0]+1)
        result=reduce_counts([counts(v[i],y[i],valid[i]) for i in spans])
        result['sustained_clips']=int(result['longest']>=10)
        return result
    return counts(v,y,valid)


def reduce_counts(rows):
    return {k:(max if k=='longest' else sum)(r[k] for r in rows) for k in rows[0]} if rows else {}


def audit_entry(e):
    rows,m=load(e)
    return dict(tag=e['tag'],name=e['name'],**describe(rows))


def run():
    manifest=read(ROOT/'manifest.json')
    assert manifest['locked']==len(read('/locks.json')['sites'])==6
    entries=manifest['train']+manifest['dev']
    assert len({e['sha'] for e in entries})==len(entries)
    table=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i,item in enumerate(pool.map(audit_entry,entries)):
            table.append(item)
            if i%100==0:
                print('scanned',i+1,'/',len(entries))
    atomic(OUT/'source.json',table)
    result={k:reduce_counts([{f:r[f] for f in r if f not in ('tag','name')} for r in table if r['name'] in names])
        for k,names in [('dev',['dev']),('expert',['expert']),('scale',['scale']),('train',['scale','expert'])]}
    assert result['train']['n']==444877 and result['dev']['n']==9598
    order=read('/out56/web/joint.json')['steps']
    clips={}
    for item in order:
        clips.setdefault(item['clip'],[]).extend(range(item['start'],item['start']+6))
    old={e['tag']:e for e in entries}
    prev=[]
    for tag,ix in clips.items():
        if tag in old:
            rows,_=load(old[tag])
        else:
            folder='out56' if tag.startswith('new-') else None
            key=tag.removeprefix('new-').removeprefix('rgb-')
            paths=[Path('/')/d/'rgb'/key/'record.json' for d in ([folder] if folder else ['out54','out55'])]
            found=[p for p in paths if p.exists()]
            assert len(found)==1,(tag,found)
            rows=read(found[0])['rows']
        prev.append(describe(rows,ix))
    result['previous']=reduce_counts(prev)
    assert result['previous']['n']==8065
    atomic(WEB/'census.json',result)
    print(result)


if __name__=='__main__':
    run()
