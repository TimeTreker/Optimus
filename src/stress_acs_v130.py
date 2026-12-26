"""Sensitivity analysis on the additional clips. Shift every LiDAR ready time, rerun the writer."""
from dataclasses import replace
from unittest.mock import patch
import sys
import numpy as np
import acs_native_stream as stream
from validate_acs_v130 import (DATA,DEST,WEB,ROOT,Path,trial,prior,trunk,read,save,
                               torch,cv2,Returns,Stream,process,interrupt,digest)
from evaluate_acs_v130 import (checkpoint,SNAP,adapt,summarize,MODELS,decode)
from history_acs_v130 import History

folder=WEB/'review'/'stress'
original=stream.queue
def delayed(tag,events,**kw):
    # Increase ready latency to at least 100 ms after receipt. Do not change capture times.
    events=[replace(e,ready=max(e.ready,e.rx+100000)) if e.source==4 else e for e in events]
    return original(tag,events,**kw)


def replay(device):
    torch.set_num_threads(3);cv2.setNumThreads(1)
    for p,d in read(WEB/'review/freeze.json').items():assert digest(Path(p).read_bytes())==d
    new,n=trial.checkpoint(Path('/v117/groups/group-004.pt'))
    old,m=prior.checkpoint(Path('/v116/groups/group-004.pt'))
    base,b=trunk.checkpoint(Path('/v115/groups/group-004.pt'))
    model,row=checkpoint(SNAP/'group-004.pt')
    assert n==m==b==row['frames']==40000
    base.base.net.writer.fast=device=='cuda'
    base.to(device).eval()
    entries={e['tag']:e for e in read(ROOT/'manifest.json')['train']}
    folder.mkdir(exist_ok=True,parents=True)
    trunk.DEST=DATA/'stress-labels'
    trunk.DEST.mkdir(exist_ok=True)
    tags=[]
    for item in read(DATA/'lock.json')['entries']:
        tag=item['tag'];tags.append(tag)
        e=entries[tag]
        file=DATA/'labels'/(tag+'.json')
        assert digest(file.read_bytes())==item['label_hash']
        output=folder/tag
        output.mkdir(exist_ok=True)
        if (output/'frames.json').exists():continue
        labels=read(file)
        src=Stream(e,0,hold=-1,drop=False)
        assert not any(f.live[4] for f in src.steps)
        # Freshness metadata only. Targets must be identical to the original schedule.
        for r in labels['rows']:r['fresh']=False
        save(trunk.DEST/file.name,labels)
        memory=Returns()
        hist=History(e['folder'],src.files)
        frames=[];trace=[]
        for _,d in trunk.paired(base,device,e,'stress',refs=True,interrupt=interrupt):
            i=d['index']
            f=src.steps[i]
            assert hist.ingest(f)
            assert all(ev.index<i for w in f.writes for ev in w.items if ev.source==4)
            k,x=hist.query(f)
            d['path']=item['path']
            v17=process(d,src,memory,old,new)
            out=adapt(v17,k,x.astype('f2').astype('f4'),model)
            orig=read(DEST/tag/f'{i}.json')
            assert orig['fixed']==d['fixed'] and orig['frame']==d['frame']
            out['cells']=orig['cells']
            fields=[decode(out['masks'].get(n,out['masks']['v17'])) for n in MODELS]
            for z in orig['cells']:
                if z.get('raised'):
                    key=z['k']
                    trace.append(dict(tag=tag,index=i,frame=int(f.frame),key=key,height=z['h'],
                        **{n:int(a[key]&3) for n,a in zip(MODELS,fields)}))
            save(output/f'{i}.json',out)
            frames.append(trial.compact(out))
            if i%50==0:
                print(tag,i,flush=True)
                save(WEB/'stress-progress.json',dict(phase='running',tag=tag,index=i))
        assert len(frames)==e['n']
        save(output/'trace.json',trace)
        save(output/'frames.json',frames)
    result=summarize(folder,tags,'stress')
    assert result['groups']['all']['v17']['raised']==272
    save(WEB/'stress-progress.json',dict(phase='done',delay_ms=100))


if __name__=='__main__':
    with patch.object(stream,'queue',delayed):
        replay(sys.argv[1])
