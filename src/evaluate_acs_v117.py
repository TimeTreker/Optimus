"""Paired sensor-only predictions. Reference decoding follows correction."""
import sys,time
from pathlib import Path
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np,torch
from acs_v117 import VERSION,Pair,probabilities,combine
from train_acs_v117 import CACHE,cache,ROOT,WEB,read,save,digest,SNAP
from evaluate_acs_v116 import lines,width,calibrate,counts,zones,regions,decode,png,aggregate,splits

OLD=Path('/v116/web/protected/g4')
NAMES=['frozen','guard','previous','uniform','trial']
SOURCE_WEB=WEB

def checkpoint(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    s=ck['progress']
    assert s['scheme']==VERSION and s['trained']>0
    assert all(digest(Path(name).read_bytes())==v for name,v in ck['version'].items())
    model=Pair()
    model.load_state_dict(ck['model'],strict=True)
    return model.eval(),s['trained']



def adapt(d,k,x,outputs):
    pred={n:decode(d['masks'][o])&31 for n,o in [('frozen','frozen'),('guard','previous'),('previous','trial')]}
    v14,v15,v16=pred.values()
    for name,q in zip(('trial','uniform'),outputs):
        pred[name]=combine(v14,v15,v16,k,x,q,name=='trial')
        diff=pred[name]^v16
        assert not (diff&28).any() and np.count_nonzero(diff)==np.count_nonzero(diff[k])
        assert not (((pred[name]&3)==1)&((v16&3)!=1)).any()
    z={a:b for a,b in d.items() if a not in ('masks','heights','conflicts','scores','evidence')}
    z.update(masks={},heights={},conflicts={},scores={})
    for name,source in [('frozen','frozen'),('guard','previous'),('previous','trial'),('uniform','trial'),('trial','trial')]:
        for field in ('heights','conflicts'):z[field][name]=d[field][source]
        z['masks'][name]=png(pred[name])
    changes=np.flatnonzero((v16[k]^pred['trial'][k])&3)
    z['evidence']=[[int(k[j]),round(float(x[j,0]),3),int(x[j,15]),int(x[j,16]),
        round(float(outputs[0][j,0]),5),int(v16[k[j]]&3),int(pred['trial'][k[j]]&3),
        round(float(outputs[0][j,1]),4),round(float(x[j,1]),3)] for j in changes]
    t=decode(d['fixed'])
    core=(t&32)>0
    occ=(t&3)==2
    known=core&((t&3)>0)
    reg=zones(t)
    cut=lines(t)
    for n,o in [('frozen','frozen'),('guard','previous'),('previous','trial'),('uniform',None),('trial',None)]:
        p=pred[n]
        if o:
            c=dict(d['scores'][o])
        else:
            c=counts(t,p,d['cells'])
            c.update(regions(t,p,reg))
            c.update(width(p,cut))
            calibrate(c,outputs[int(n=='uniform')][known[k],0],occ[k][known[k]])
        b=(v16&3)==2
        a=(p&3)==2
        for key,mask in [('removed',b&~a),('added',a&~b)]:
            c[key+'_true']=int((mask&known&occ).sum())
            c[key+'_false']=int((mask&known&~occ).sum())
            c[key+'_unknown']=int((mask&core&~known).sum())
        z['scores'][n]=c
    return z


def compact(d):
    return {k:d[k] for k in ('tag','path','split','index','frame','valid','fresh','scores')}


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



if __name__=='__main__':main()
