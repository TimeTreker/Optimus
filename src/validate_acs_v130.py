"""Frozen holdout. Re-run the trunk once, then fork all readouts at the same instant."""
from pathlib import Path
from time import time
import sys,shutil
import torch,cv2,numpy as np
from acs_staged import ROOT,WEB,save,read,digest
import evaluate_acs_v115 as trunk
import evaluate_acs_v116 as prior
import evaluate_acs_v117 as trial
from prepare_acs_v116 import Stream,Returns,evidence
from train_acs_v16_full import EXIT

DATA=ROOT/'holdout'
DEST=WEB/'blind'


def interrupt():
    if EXIT.exists():raise SystemExit(75)


def process(d,src,memory,old,new):
    f=src.steps[d['index']]
    assert d['frame']==f.frame
    k,x=evidence(src,f,memory)
    x=x.astype('f2').astype('f4')
    t=torch.from_numpy(x)
    v16=prior.adapt(d,k,x,prior.probabilities(old,t),True)
    from refine_acs_v117 import apply
    q=trial.probabilities(new,t)
    return apply(trial.adapt(v16,k,x,q),k,x,q)


def main(device):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    snap=Path('/v117/groups/group-004.pt')
    new,n=trial.checkpoint(snap)
    old,m=prior.checkpoint(Path('/v116/groups/group-004.pt'))
    base,b=trunk.checkpoint(Path('/v115/groups/group-004.pt'))
    assert n==m==b==40000
    base.base.net.writer.fast=device=='cuda'
    base.to(device).eval()
    catalog=read(DATA/'lock.json')
    lock=digest((DATA/'lock.json').read_bytes())
    assert lock==read(WEB/'holdout.json')['digest']
    entries={e['tag']:e for e in read(ROOT/'manifest.json')['train']}
    training=read(trial.CACHE/'index.json')['items']
    trunk.DEST=DATA/'labels'
    DEST.mkdir(exist_ok=True)
    allrows=[]
    sig=dict(split=lock,weights=digest(snap.read_bytes()),code=digest(Path('acs_v117.py').read_bytes()))
    if (DEST/'frozen.json').exists():assert sig==read(DEST/'frozen.json')
    else:save(DEST/'frozen.json',sig)
    def report(phase,tag,j):
        save(WEB/'validating.json',dict(phase=phase,tag=tag,device=device,seen=len(allrows)+j,
             total=catalog['totals']['n'],updated=time()))
    for row in catalog['entries']:
        tag=row['tag']
        e=entries[tag]
        assert row['sha']==e['sha'] and tag not in training
        assert digest((trunk.DEST/(tag+'.json')).read_bytes())==row['label_hash']
        folder=DEST/tag
        folder.mkdir(exist_ok=True)
        done=folder/'frames.json'
        if done.exists():
            allrows.extend(read(done))
            continue
        print('START',tag,device,flush=True)
        report('running',tag,0)
        frames=[]
        memory=Returns()
        src=Stream(e,0,hold=-1,drop=False)
        for _,d in trunk.paired(base,device,e,'blind',refs=True,interrupt=interrupt):
            i=d['index']
            d['path']=row['path']
            out=process(d,src,memory,old,new)
            from refine_acs_v117 import project_cells
            project_cells(out['cells'],src.supervision,i)
            for cam in ('front','rear','left','right'):
                shutil.copyfile(Path(e['folder'])/src.files[i][cam],folder/f'{i}-{cam}.jpg')
            save(folder/f'{i}.json',out)
            entry=trial.compact(out)
            entry['separate']=i in row['separate']
            frames.append(entry)
            if (i+1)%20==0:report('running',tag,len(frames))
        assert len(frames)==e['n']
        save(done,frames)
        allrows.extend(frames)
        print('COMPLETE',tag,len(allrows),flush=True)
    assert len(allrows)==catalog['totals']['n']
    save(DEST/'index.json',allrows)
    save(DEST/'metrics.json',trial.aggregate(allrows))
    report('done','',0)


if __name__=='__main__':main(sys.argv[1])
