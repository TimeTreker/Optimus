"""Identical four-group schedule. Target construction is separate from the online reader."""
import io,sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from collections import Counter
import cv2,numpy as np,torch
from acs_staged import ROOT,WEB,read,save,digest
from acs_v12_labels import Stream,table
from acs_v112 import XY
from history_acs_v130 import History,DIM
from acs_v115_loss import protection
from train_acs_v110 import plans

CACHE=ROOT/'async'
OLD=Path('/v117/web/selective')


def clips():
    m,ix,groups,schedule=plans()
    meta=read(ROOT/'returns/index.json')['items']
    train=[(e,epoch,g['id'],'train') for g,block in zip(groups,schedule)
           for pair in block for _,e,epoch,a,b in pair if a==0]
    assert len(train)==163 and sum(e['n'] for e,_,_,_ in train)==40000
    for e,ep,g,_ in train:
        z=meta[e['tag']]
        assert z['epoch']==ep and z['group']==g and z['sha']==e['sha']
    db={e['tag']:e for e in m['train']}
    tasks=train+[(e,0,0,'g4') for e in m['dev']]
    for split,p in [('validation',Path('/v117/holdout/lock.json')),('blind',ROOT/'holdout/lock.json')]:
        tasks.extend((db[r['tag']],0,0,split) for r in read(p)['entries'])
    assert len({t[0]['sha'] for t in tasks})==len(tasks) and m['locked']==6
    return tasks


def labels(y,i,r,k,sem):
    state=y.project(i,i,0)[0]
    confirmed=np.zeros(20000,bool)
    for cell in r['cells']:
        j=cell['k']
        assert state[j]==cell['old']
        state[j]=cell['new'] if cell.get('flat') or cell.get('raised') else 0
        confirmed[j]=bool(cell.get('raised'))
    tr=y.transform[i,0]
    uv=(XY[k]-tr[2])@tr[:2].T
    ij=np.floor((uv+[8,16])/[36/64,32/64]).astype(int)
    core=((ij>=0)&(ij<64)).all(1)
    road=np.zeros(len(k),bool)
    road[core]=table(y.expert,'road')[y.scene[i]][tuple(ij[core].T)]>0
    return np.column_stack((state[k],road,confirmed[k],sem[k],core)).astype('u1')


def build(task):
    e,epoch,group,split=task
    tag=e['tag']
    train=group>0
    path=CACHE/(tag+'.npz')
    meta=CACHE/(tag+'.json')
    if meta.exists():
        info=read(meta)
        assert info['sha']==e['sha'] and info['sha_cache']==digest(path.read_bytes()) and info['version']==VERSION
        return info
    src=Stream(e,epoch,**({} if train else dict(hold=-1,drop=False)))
    memory=History(e['folder'],src.files)
    if train:
        frame,sem=protection(tag,e['sha'])
        sem=sem.numpy()
        rows=read(ROOT/'labels'/(tag+'.json'))['rows']
    xparts=[];yparts=[];keys=[];offsets=[0];ticks=[];lags=[]
    c=Counter()
    for f in src.steps:
        late=memory.ingest(f)
        assert late!=f.live[4]
        i=f.index
        ticks.append(f.frame);lags.append(late)
        c.update(frames=1,late=int(late))
        if train or late:
            k,x=memory.query(f)
            if train:
                r=rows[i]
                assert r['frame']==frame[i]==f.frame and r['valid']==bool(src.supervision.usable[i])
                if len(k) and r['valid']:
                    y=labels(src.supervision,i,r,k,sem[i,0])
                    keep=y[:,0]>0
                    k,x,y=k[keep],x[keep],y[keep]
                else:
                    x=x[:0];k=k[:0];y=np.empty((0,5),'u1')
                yparts.append(y)
                c.update(positive=int((y[:,0]==2).sum()),confirmed=int(y[:,2].sum()),
                         road_negative=int(((y[:,0]!=2)&(y[:,1]==1)).sum()),active=int(len(k)>0))
            xparts.append(x.astype('f2'))
            keys.append(k.astype('u2'))
            c['cells']+=len(k)
        offsets.append(c['cells'])
    d=dict(frame=np.asarray(ticks),late=np.asarray(lags),offsets=np.array(offsets),
           key=np.concatenate(keys),x=np.concatenate(xparts))
    if train:d['y']=np.concatenate(yparts)
    with path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**d)
    path.with_suffix('.tmp').replace(path)
    info=dict(tag=tag,sha=e['sha'],group=group,epoch=epoch,split=split,counts=c,sha_cache=digest(path.read_bytes()),version=VERSION)
    save(meta,info)
    return info


def cache(info):
    raw=(CACHE/(info['tag']+'.npz')).read_bytes()
    assert digest(raw)==info['sha_cache']
    with np.load(io.BytesIO(raw),allow_pickle=False) as f:
        assert ('y' in f.files)==bool(info['group'])
        return {k:f[k] for k in f.files}


def main(mini):
    global VERSION
    VERSION={n:digest(Path(n).read_bytes()) for n in ['history_acs_v130.py','prepare_acs_v130.py']}
    cv2.setNumThreads(1);torch.set_num_threads(1)
    CACHE.mkdir(exist_ok=True)
    tasks=clips()
    if mini:tasks=tasks[:2]+[t for t in tasks if t[0]['tag']=='expert-191']
    result={};c=Counter()
    with ProcessPoolExecutor(max_workers=3 if mini else 23,mp_context=get_context('fork')) as pool:
        for entry in pool.map(build,tasks):
            result[entry['tag']]=entry
            if entry['group']:c.update(entry['counts'])
            if len(result)%8==0:print(len(result),c,flush=True)
    save(CACHE/('mini.json' if mini else 'index.json'),dict(version=VERSION,items=result,counts=c))
    print('CACHE',len(result),c,flush=True)


if __name__=='__main__':main(sys.argv[1]=='mini')
