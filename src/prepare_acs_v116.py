"""V1.16 point-supported inputs. All truth is kept separate from model inputs."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
from multiprocessing import get_context
import os,sys,io
import numpy as np
import cv2,torch
from acs_v112 import current_scan,N,XY
from acs_v12_labels import Stream,table
from acs_v113_loss import verified
from acs_v115_loss import protection
from labels_acs_v112 import cloud
from train_acs_native_points import native
from train_acs_v110 import plans
from acs_staged import ROOT,WEB,read,save,digest
from returns_acs_v116 import Returns

CACHE=ROOT/'returns'


def evidence(source,step,mem):
    points=native(cloud(source.supervision.files[step.index]))[1] if current_scan(step) else None
    k,x=mem.read(step,points)
    assert np.isfinite(x).all()
    return k,x


def targets(source,f,r,k,x,prot):
    y=source.supervision
    i=f.index
    assert f.frame==r['frame'] and i==r['i'] and y.usable[i]==r['valid']
    labels=np.zeros((len(k),6),np.float32)
    c=Counter(frames=1,valid=int(y.usable[i]),fresh=int(len(k)>0))
    if not y.usable[i] or not len(k):
        return labels,c
    c['supervised']=1
    state=y.project(i,i,0)[0]
    height=np.full(N,-1.,'f4')
    for cell in r['cells']:
        j=cell['k']
        assert state[j]==cell['old']
        state[j]=cell['new'] if cell.get('raised') or cell.get('flat') else 0
        if state[j]:height[j]=max(0,cell['h'])
    R,T=y.transform[i,0,:2],y.transform[i,0,2]
    uv=(XY[k]-T)@R.T
    ij=np.floor((uv+[8,16])/[36/64,32/64]).astype(int)
    core=((ij>=0)&(ij<64)).all(1)
    gt=table(y.expert,'road')[y.scene[i]].astype('u1')
    road=np.zeros(len(k),bool)
    edge=road.copy()
    road[core]=gt[tuple(ij[core].T)]>0
    gradient=cv2.morphologyEx(gt,cv2.MORPH_GRADIENT,np.ones((3,3),'u1'))
    edge[core]=gradient[tuple(ij[core].T)]>0
    pos=state[k]==2
    neg=(state[k]>0)&~pos
    semantic=prot[0,k]
    # Only discounts already distant negatives with repeated flat support.
    protect=road|edge|(semantic>0)|(core&(state[k]==1))|pos
    flat=(x[:,11]>0)&(abs(x[:,0])<=.12)&(x[:,1]<=.12)
    safe=flat&(x[:,7]==0)&(x[:,15]>0)&(x[:,16]==0)&~protect&neg
    w=np.where(safe,prot[1,k]*.01,1.)
    assert (w[protect]==1).all() and w.min()>=.199
    labels[:]=np.stack([state[k],w,core,edge,road,height[k]],1)
    c.update({key:int(v.sum()) for key,v in dict(positive=pos,negative=neg,discount=w<1,
        protected_discount=(w<1)&protect,full_road=neg&((semantic==4)|road),
        full_sidewalk=neg&(semantic==1),full_shoulder=neg&(semantic==2),
        history=x[:,14]>0,high=height[k]>=.18,low=(height[k]>=.18)&(height[k]<.4)).items()})
    return labels,c


def prepare(job):
    e,epoch,group=job
    train=group>0
    src=Stream(e,epoch,**({} if train else dict(hold=-1,drop=False)))
    tag=e['tag']
    if train:
        frames,prot=protection(tag,e['sha'])
        prot=prot.numpy()
        rows=verified(tag,e['sha'])
    memory=Returns()
    counts=Counter()
    features=[]; keys=[]; offsets=[0]; labels=[]; ticks=[]
    for f in src.steps:
        k,x=evidence(src,f,memory)
        if train:
            assert f.frame==frames[f.index]
            y,c=targets(src,f,rows[f.index],k,x,prot[f.index])
            counts.update(c)
            labels.append(y)
        features.append(x.astype('f2'))
        keys.append(k.astype('u2'))
        ticks.append(f.frame)
        offsets.append(offsets[-1]+len(k))
    obj=dict(frame=np.asarray(ticks),offsets=np.asarray(offsets),key=np.concatenate(keys),x=np.concatenate(features))
    if train:obj['y']=np.concatenate(labels).astype('f4')
    p=CACHE/(tag+'.npz')
    with p.with_suffix('.part').open('wb') as out:np.savez(out,**obj)
    p.with_suffix('.part').replace(p)
    return tag,dict(sha=e['sha'],digest=digest(p.read_bytes()),counts=counts,n=e['n'],group=group,epoch=epoch)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    m,ix,groups,seq=plans()
    entries={}
    for i,plan in enumerate(seq,1):
        for pair in plan:
            for _,e,epoch,a,b in pair:
                if not a:
                    assert e['tag'] not in entries
                    entries[e['tag']]=(e,epoch,i)
    assert len(entries)==163 and sum(e['n'] for e,_,_ in entries.values())==40000
    assert {e['path'] for e in m['dev']}.isdisjoint(e['path'] for e,_,_ in entries.values() if 'path' in e)
    jobs=list(entries.values())+[(e,0,0) for e in m['dev']]
    CACHE.mkdir(exist_ok=True)
    small='mini' in sys.argv
    if small:jobs=jobs[:2]+[next(j for j in jobs if j[0]['tag']=='dev-772')]
    out={}; total=Counter()
    with ProcessPoolExecutor(max_workers=3 if small else 18,mp_context=get_context('fork')) as pool:
        for tag,item in pool.map(prepare,jobs):
            total.update(item['counts'])
            out[tag]=item
            if len(out)%8==0 or small:print('cached',len(out),tag,total['frames'],flush=True)
    assert not total['protected_discount'] and total['discount']>0
    if not small:assert len(out)==206 and total['frames']==40000
    name='mini' if small else 'index'
    save(CACHE/(name+'.json'),dict(manifest=ix['manifest'],items=out,counts=total,
        source={q:digest(Path(q).read_bytes()) for q in ('returns_acs_v116.py','prepare_acs_v116.py')}))
    print(name,total,flush=True)


if __name__=='__main__':main()
