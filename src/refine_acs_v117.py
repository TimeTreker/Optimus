"""Apply the predeclared selective readout to exactly the same paired outputs."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import cv2,torch,sys
import numpy as np
from evaluate_acs_v117 import (ROOT,WEB,read,save,digest,CACHE,cache,decode,png,counts,zones,regions,
                               probabilities,checkpoint,SNAP,aggregate,compact)
from prepare_acs_v116 import evidence,Returns,Stream
from labels_acs_v112 import cloud,label_frame,RIG,project
from publish_acs_v117 import publish

OUT=WEB/'selective'


def project_cells(cells,y,i):
    if not cells:return
    raw=cloud(y.files[i])
    ids=label_frame(y,i,raw)[0]
    for cell in cells:
        pts=raw[ids==cell['k'],:3]
        if not len(pts):continue
        cell['pixels']={}
        for name in ('front','rear','left','right'):
            cam=RIG[name]
            u,v,z=[p[0] for p in project(pts,cam,[cam['mount']['yaw_deg']])]
            sel=(u>=0)&(u<480)&(v>=0)&(v<270)&(z>0)
            if sel.any():cell['pixels'][name]=[round(float(u[sel].mean())),round(float(v[sel].mean()))]


def apply(d,k,x,out,areas=None):
    for field in ('scores','masks','heights','conflicts'):
        d[field]['raw']=d[field]['trial']
    baseline=[decode(d['masks'][n])&31 for n in ('frozen','guard','previous')]
    v16=baseline[-1]
    pred={}
    for name,est in zip(('trial','uniform'),out):
        old=decode(d['masks'][name])&31
        pred[name]=publish(*baseline,old,k,x,est,name=='trial')
        delta=pred[name]^v16
        assert not (delta&28).any() and np.count_nonzero(delta)==np.count_nonzero(delta[k])
        assert not (((pred[name]&3)==1)&((v16&3)!=1)).any()
    d['probes']={}
    for name,a in zip(('confidence','margin'),out[0].T):
        chart=np.zeros(20000,'u1')
        chart[k]=np.rint(a*254+1).astype('u1')
        d['probes'][name]=png(chart)
    changes=np.flatnonzero((v16[k]^pred['trial'][k])&3)
    d['evidence']=[[int(k[j]),round(float(x[j,0]),3),int(x[j,15]),int(x[j,16]),
                   round(float(out[0][j,0]),5),int(v16[k[j]]&3),int(pred['trial'][k[j]]&3),
                   round(float(out[0][j,1]),4),round(float(x[j,1]),3),round(float(x[j,3]),4),
                   round(float(x[j,4]),4)] for j in changes]
    # Only scores below this point see the reference.
    t=decode(d['fixed'])
    reg=zones(t)
    core=(t&32)>0
    occ=(t&3)==2
    known=core&((t&3)>0)
    for n,p in pred.items():
        d['masks'][n]=png(p)
        c=dict(d['scores'][n])
        c.update(counts(t,p,d['cells']))
        c.update(regions(t,p,reg))
        b=(v16&3)==2
        a=(p&3)==2
        for key,mask in [('removed',b&~a),('added',a&~b)]:
            c[key+'_true']=int((mask&known&occ).sum())
            c[key+'_false']=int((mask&known&~occ).sum())
            c[key+'_unknown']=int((mask&core&~known).sum())
        d['scores'][n]=c
    if areas is not None:
        valid=core[k]
        truth=areas[k]==2
        margin=out[0][:,1]>=.15
        d['scores']['trial'].update(margin_n=int(valid.sum()),margin_gt=int((valid&truth).sum()),
            margin_hit=int((valid&truth&margin).sum()),margin_pred=int((valid&margin).sum()))
        for n,mask in d['masks'].items():
            q=(decode(mask)&3)==2
            d['scores'][n].update(shoulder_tp=int((known&occ&q&(areas==2)).sum()),
                                   shoulder_fp=int((known&~occ&q&(areas==2)).sum()))
    return d


def process(task):
    split,tag=task
    independent=split=='validation'
    g=4 if independent else int(split[1])
    model,n=checkpoint(SNAP/f'group-{g:03d}.pt')
    assert n==10000*g
    src=WEB/split/tag
    target=OUT/split/tag
    target.mkdir(parents=True,exist_ok=True)
    area=read((WEB/'areas17' if independent else Path('/v115/web/areas'))/(tag+'.json'))
    if independent:
        entry=next(e for e in read(ROOT/'manifest.json')['train'] if e['tag']==tag)
        clip=Stream(entry,0,hold=-1,drop=False)
        memory=Returns()
    else:
        block=cache(tag,read(CACHE/'index.json')['items'][tag],False)
    rows=[]
    for r in read(src/'frames.json'):
        i=r['index']
        d=read(src/f'{i}.json')
        if independent:
            f=clip.steps[i]
            assert f.frame==r['frame']
            k,x=evidence(clip,f,memory)
            x=x.astype('f2').astype('f4')
        else:
            a,b=block['offsets'][i:i+2]
            k=block['key'][a:b].astype(int)
            x=block['x'][a:b].astype('f4')
        assert d['frame']==r['frame']==area[i][0]
        q=apply(d,k,x,probabilities(model,torch.from_numpy(x)),decode(area[i][1]))
        if independent:project_cells(q['cells'],clip.supervision,i)
        save(target/f'{i}.json',q)
        rows.append(dict(compact(q),separate=r.get('separate',False)))
    save(target/'frames.json',rows)
    print(split,tag,len(rows),flush=True)
    return tag


def main(validation):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    hashes={n:digest(Path(n).read_bytes()) for n in ['acs_v117.py','publish_acs_v117.py','refine_acs_v117.py',
            str(ROOT/'holdout/lock.json'),str(SNAP/'group-004.pt')]}
    if (OUT/'policy.json').exists():assert read(OUT/'policy.json')==hashes
    else:
        assert not validation
        save(OUT/'policy.json',hashes)
    results=[]
    with ProcessPoolExecutor(max_workers=9,mp_context=get_context('fork')) as pool:
        for split in (['validation'] if validation else ['g1','g2','g3','g4']):
            tags=list(dict.fromkeys(r['tag'] for r in read(WEB/split/'index.json')))
            list(pool.map(process,[(split,t) for t in tags]))
            rows=[r for t in tags for r in read(OUT/split/t/'frames.json')]
            groups=aggregate(rows)
            save(OUT/split/'index.json',rows)
            save(OUT/split/'metrics.json',groups)
            if not validation:
                results.append(dict(read(WEB/'live.json')['done'][int(split[1])-1],metrics=groups))
                save(OUT/'group-results.json',results)


if __name__=='__main__':main('validation' in sys.argv)
