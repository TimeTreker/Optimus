"""Paired V1.16 audit. Read only the V1.15 predictions before scoring."""
import io,sys,time
from collections import Counter,defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import cv2,numpy as np,torch
from acs_v116 import Pair,VERSION,combine,probabilities,CROSS
from train_acs_v116 import cache,CACHE,WEB,ROOT,read,save,digest,SNAP
from evaluate_acs_v115 import counts,regions,zones,png,decode,aggregate
from evaluate_acs_v113 import splits

from protect_acs_v116 import protect
SOURCE_WEB=WEB
PROTECTED='protected' in sys.argv
if PROTECTED:WEB=WEB/'protected'
OLD=Path('/v115/web/g4')
NAMES=['frozen','previous','guard','uniform']+(['raw'] if PROTECTED else [])+['trial']


def checkpoint(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    s=ck['progress']
    assert s['scheme']==VERSION and s['trained']>0
    assert all(digest(Path(name).read_bytes())==v for name,v in ck['version'].items())
    model=Pair()
    model.load_state_dict(ck['model'],strict=True)
    return model.eval(),s['trained']


def lines(t):
    # Cross sections on the reference road contour. Sample along the dominant
    # grid axis of its normal. Keep only complete 11-cell cuts in the scored area.
    core=((t&32)>0).reshape(200,100)
    road=((t&4)>0).reshape(200,100).astype('f4')
    edge=((t&8)>0).reshape(200,100)
    x,y=np.where((road>0)&(cv2.erode(road,CROSS)==0)&edge&core)
    smooth=cv2.GaussianBlur(road,(5,5),1.)
    dx=np.abs(cv2.Sobel(smooth,-1,0,1)[x,y])
    dy=np.abs(cv2.Sobel(smooth,-1,1,0)[x,y])
    valid=(np.maximum(dx,dy)>.25)
    step=np.where(dx>=dy,100,1)
    valid&=np.where(dx>=dy,(x>=5)&(x<195),(y>=5)&(y<95))
    ii=(x*100+y)[valid,None]+step[valid,None]*np.arange(-5,6)
    ii=ii[core.ravel()[ii].all(1)]
    return ii,edge.ravel()[ii].sum(1)


def width(p,ref):
    ii,gt=ref
    span=((p[ii]&8)>0).sum(1)
    return dict(width_n=len(span),width_pred=int(span.sum()),width_gt=int(gt.sum()),
                width_error=int(abs(span-gt).sum()),width_over=int((span>gt).sum()),
                width_under=int((span<gt).sum()))


def calibrate(c,p,target):
    c['p_n']=len(p)
    if not len(p):return
    c['p_error']=float(np.square(p-target.astype(float)).sum())
    ids=np.minimum((p*10).astype(int),9)
    for key,w in [('n',None),('y',target),('p',p)]:
        for i,v in enumerate(np.bincount(ids,weights=w,minlength=10)):
            c['cal_'+key+str(i)]=float(v)


def adapt(d,keys,x,outputs,protected=PROTECTED):
    # Predictions are 5 bits only. Ground truth and evaluation crop remain unread
    # until after both corrections and the physical comparison have run.
    baseline=decode(d['masks']['trial'])&31
    height=decode(d['heights']['trial'])
    pred={'previous':baseline,'frozen':decode(d['masks']['previous'])&31}
    estimates={'trial':outputs[0],'uniform':outputs[1],'guard':outputs[0]}
    for n,est in estimates.items():
        pred[n]=combine(baseline,height,keys,x,est,n)
    models=NAMES
    if protected:
        pred['raw']=pred['trial']
        for n in ('trial','uniform','guard'):pred[n]=protect(baseline,pred[n])
        estimates['raw']=outputs[0]
        models=['frozen','previous','guard','uniform','raw','trial']
    t=decode(d['fixed'])
    region=zones(t)
    core=(t&32)>0
    occ=(t&3)==2
    known=core&((t&3)>0)
    measured=known[keys]
    cut=lines(t)
    original=(baseline&3)==2
    result={k:v for k,v in d.items() if k not in ('masks','heights','conflicts','scores')}
    result.update(masks={},scores={},heights={},conflicts={})
    for n in models:
        old='previous' if n=='frozen' else 'trial'
        p=pred[n]
        c=counts(t,p,d['cells'])
        c.update(regions(t,p,region))
        if n in ('frozen','previous'):
            saved=d['scores'][old]
            assert all(saved[k]==v for k,v in c.items())
        c.update(width(p,cut))
        if n in ('trial','uniform','raw'):
            calibrate(c,estimates[n][measured,0],occ[keys][measured])
        occupied=(p&3)==2
        rejected=original&~occupied
        promoted=~original&occupied
        if n in estimates:
            assert not ((p^baseline)&(4|16)).any()
            assert not (((p&3)==1)&((baseline&3)!=1)).any()
            assert (promoted|rejected).sum()==(promoted|rejected)[keys].sum()
            assert not (rejected&((p&3)!=0)).any()
            assert not rejected[keys[x[:,13]>0]].any()
            if n=='trial':
                assert not rejected[keys[x[:,16]>0]].any()
        for action,z in [('removed',rejected),('added',promoted)]:
            c[action+'_true']=int((known&occ&z).sum())
            c[action+'_false']=int((known&~occ&z).sum())
            c[action+'_unknown']=int((core&~known&z).sum())
        result['scores'][n]=c
        result['masks'][n]=png(p)
    # Height and the free logit conflict channel are from the frozen upstream model.
    for field in ('heights','conflicts'):
        result[field]={n:d[field]['previous' if n=='frozen' else 'trial'] for n in models}
    # Local inspection of the confidence and past support at changed cells.
    change=((pred['trial'][keys]^baseline[keys])&3)>0
    result['evidence']=[[int(keys[i]),round(float(x[i,0]),3),int(x[i,15]),int(x[i,16]),
                         round(float(outputs[0][i,0]),5),int(baseline[keys[i]]&3),int(pred['trial'][keys[i]]&3)]
                        for i in np.flatnonzero(change)]
    return result


def job(args):
    group,tag,meta=args
    model,trained=checkpoint(SNAP/f'group-{group:03d}.pt')
    assert trained==10000*group and meta['group']==0
    block=cache(tag,meta,False)
    folder=WEB/f'g{group}'/tag
    folder.mkdir(exist_ok=True,parents=True)
    records=[]
    for i,frame in enumerate(block['frame']):
        d=read(OLD/tag/(str(i)+'.json'))
        assert d['tag']==tag and d['frame']==frame and d['index']==i
        a,b=block['offsets'][i:i+2]
        x=block['x'][a:b].astype('f4')
        assert d['fresh'] or not len(x)
        out=probabilities(model,torch.from_numpy(x))
        r=adapt(d,block['key'][a:b].astype(int),x,out)
        save(folder/(str(i)+'.json'),r)
        records.append({k:r[k] for k in ('tag','path','split','index','frame','valid','fresh','scores')})
    save(folder/'frames.json',records)
    return tag,len(records)


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    m=read(ROOT/'manifest.json')
    WEB.mkdir(exist_ok=True)
    ix=read(SOURCE_WEB/'groups-10k.json')
    sets=splits(m,ix)
    idx=read(CACHE/'index.json')
    state=read(SOURCE_WEB/'live.json')
    assert state['trained']==40000 and state['closed']==4
    results=[]
    if PROTECTED:
        assert (SOURCE_WEB/'final.json').is_file()
        for artifact in ('audit','device.json','paired-test.json','protection.json','baseline.json'):
            link=WEB/artifact
            if not link.exists():link.symlink_to('../'+artifact)
    with ProcessPoolExecutor(max_workers=10,mp_context=get_context('fork')) as pool:
        for g in [1,2,3,4]:
            jobs=[]
            for split,entries in sets.items():
                if g<4 and split not in ('quick','positive'):continue
                for e in entries:
                    meta=idx['items'][e['tag']]
                    assert meta['sha']==e['sha']
                    jobs.append((g,e['tag'],meta))
            n=0
            root=WEB/f'g{g}'
            for tag,count in pool.map(job,jobs):
                n+=count
                save(WEB/'live.json',dict(state,phase='evaluate',eval_group=g,dev_frames=n,
                    dev_total=9598 if g==4 else 1350,updated=time.time()))
                print('CHECK',g,tag,n,flush=True)
            rows=[r for _,tag,_ in jobs for r in read(root/tag/'frames.json')]
            assert len(rows)==(9598 if g==4 else 1350)
            assert sum(r['valid'] for r in rows)==(9555 if g==4 else 1344)
            parts=aggregate(rows)
            save(root/'metrics.json',parts)
            save(root/'index.json',rows)
            results.append(dict(state['done'][g-1],metrics=parts))
            save(WEB/'group-results.json',results)
            print('GROUP',g,parts['quick']['trial']['in_fp'],flush=True)
    save(WEB/'live.json',dict(state,phase='done',updated=time.time()))


def smoke():
    torch.set_num_threads(2)
    net,n=checkpoint(SNAP/'group-001.pt')
    tag='dev-772'
    meta=read(CACHE/'index.json')['items'][tag]
    b=cache(tag,meta,False)
    for i in range(20):
        d=read(OLD/tag/(str(i)+'.json'))
        a,z=b['offsets'][i:i+2]
        x=b['x'][a:z].astype('f4')
        out=probabilities(net,torch.from_numpy(x))
        result=adapt(d,b['key'][a:z].astype(int),x,out)
        assert set(result['scores'])==set(NAMES)
    print('PASS',n,tag,i+1)


if __name__=='__main__':
    if 'smoke' in sys.argv:smoke()
    else:main()
