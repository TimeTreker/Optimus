"""Reconcile V1.15 -> V1.16 changes BEFORE fitting V1.17. No inference here."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from collections import Counter
import csv,cv2,torch
import numpy as np
from acs_staged import WEB,read,save
from acs_v111_review import decode
from audit_acs_v114 import zones
from train_acs_v116 import CACHE,cache
from acs_v112 import area_sum

OLD=Path('/v116/web/protected')
AREA=Path('/v115/web/areas')


def inspect(tag):
    src=read(AREA/(tag+'.json'))
    block=cache(tag,read(CACHE/'index.json')['items'][tag],False)
    root=OLD/'g4'/tag
    rows=[];cells=[]
    for r in read(root/'frames.json'):
        i=r['index']
        assert block['frame'][i]==r['frame']==src[i][0]
        row={k:r[k] for k in ('path','tag','index','frame','valid','fresh')}
        row.update(shoulder=0,far_add=0,far_remove=0,far_hit=0)
        rows.append(row)
        if not r['valid']:continue
        s=r['scores']['trial']
        if not sum(s[k] for k in ('removed_true','added_true','added_false','removed_false')):continue
        d=read(root/(str(i)+'.json'))
        t=decode(d['fixed'])
        land=decode(src[i][1])
        v14,v15,v16=[decode(d['masks'][name])&31 for name in ('frozen','previous','trial')]
        known=((t&32)>0)&((t&3)>0)
        occ=(t&3)==2
        far=zones(t)[2]
        add=((v16&3)==2)&((v15&3)!=2)&known
        rem=((v16&3)!=2)&((v15&3)==2)&known
        road=(v15&4)>0
        n1=area_sum(((v15&3)==2).astype(float),3)
        n2=area_sum(road.astype(float),3)
        ev={v[0]:v for v in d['evidence']}
        a,b=block['offsets'][i:i+2]
        keys=block['key'][a:b]
        for kind,mask in [('shoulder',rem&occ&(land==2)),('far_add',add&~occ&far),
                          ('far_remove',rem&~occ&far),('far_hit',add&occ&far)]:
            for key in np.flatnonzero(mask):
                j=int(key)
                u=int(keys.searchsorted(j))
                assert keys[u]==j
                x=block['x'][a+u].astype('f4')
                _,h,flat,rise,p,before,after=ev[j]
                assert (before,after,flat,rise)==(v15[j]&3,v16[j]&3,x[15],x[16])
                cells.append(dict(path=r['path'],tag=tag,frame=r['frame'],index=i,key=j,kind=kind,land=int(land[j]),
                    state=int(t[j]&3),v14=int(v14[j]&3),v15=before,v16=after,road=int(road[j]),edge=int(bool(v15[j]&8)),
                    occ9=int(n1[j]),road9=int(n2[j]),h=h,spread=float(x[1]),sigma=float(x[3]),slope=float(x[4]),
                    returns=round(float(np.expm1(x[6]))),points5=round(float(x[7]*5)),support5=round(float(x[8]*5)),
                    plane=int(x[11]),prior=int(x[14]),flat=flat,rise=rise,conf=p))
                row[kind]+=1
    return rows,cells


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    tags=[r['tag'] for r in read(OLD/'final.json')['clips']]
    frames=[];cells=[]
    with ProcessPoolExecutor(max_workers=9,mp_context=get_context('fork')) as pool:
        for f,c in pool.map(inspect,tags):
            frames.extend(f)
            cells.extend(c)
    for name,rows in [('frames',frames),('cells',cells)]:
        with (WEB/'audit'/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    out={}
    assert len(frames)==9598 and sum(r['valid'] for r in frames)==9555
    for k in ('shoulder','far_add','far_remove','far_hit'):
        q=[z for z in cells if z['kind']==k]
        out[k]=dict(n=len(q),paths=Counter(z['path'] for z in q),frames=sum(r[k]>0 for r in frames),
          v14=sum(z['v14']==2 for z in q),edge=sum(z['edge'] for z in q),road=sum(z['road'] for z in q),
          single=sum(z['returns']==1 for z in q),flat=sum(z['flat']>0 for z in q),rise=sum(z['rise']>0 for z in q),
          spread=sum(z['spread']>=.18 for z in q),dense=sum(z['occ9']>=3 for z in q),
          land=Counter(z['land'] for z in q),plane=sum(z['plane'] for z in q),conf99=sum(z['conf']>=.99 for z in q),
          quantiles={col:np.quantile([z[col] for z in q],[.1,.5,.9]).round(4).tolist() for col in ('conf','h','spread','sigma','road9','occ9','points5','support5')})
        print(k,out[k])
    assert out['shoulder']['n']==61 and out['far_add']['n']-out['far_remove']['n']==249
    save(WEB/'audit/causes.json',out)


if __name__=='__main__':main()
