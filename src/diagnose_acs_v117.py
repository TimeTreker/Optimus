"""Development-only diagnostic of the permissive V1.17 shoulder veto."""
from pathlib import Path
from collections import Counter
import numpy as np
from acs_staged import WEB,read
from acs_v112 import area_sum
from evaluate_acs_v117 import decode,OLD
from train_acs_v117 import CACHE
from concurrent.futures import ProcessPoolExecutor


def diagnose(tag):
    folder=WEB/'g4'/tag
    out=[]
    area=read(Path('/v115/web/areas')/(tag+'.json'))
    rows=[r for r in read(folder/'frames.json') if r['valid'] and sum(r['scores']['trial'][k] for k in ('added_true','added_false'))]
    if not rows:return []
    with np.load(CACHE/(tag+'.npz')) as data:
        x,k,offset=data['x'],data['key'],data['offsets']
    for r in rows:
        i=r['index']
        d=read(folder/f'{i}.json')
        a,b,c=[decode(d['masks'][n]) for n in ('frozen','guard','previous')]
        t=decode(d['fixed'])
        land=decode(area[i][1])
        n=area_sum(((b&3)==2).astype(float),3)
        u=area_sum(((b&4)>0).astype(float),3)
        for key,h,flat,rise,p,old,now,s,spread in d['evidence']:
            if now!=2 or not t[key]&32 or not t[key]&3:continue
            sl=slice(offset[i],offset[i+1])
            v=x[sl][np.searchsorted(k[sl],key)]
            out.append([int(t[key]&3==2),int(t[key]&4>0),int(land[key]==2),n[key],u[key],int(a[key]&3==2),
                        int(b[key]&8>0),p,s,h,flat,spread,v[7],v[3],v[4],v[20],v[22],v[8]])
    return out


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=np.array([r for part in pool.map(diagnose,[c['tag'] for c in read(OLD.parent/'final.json')['clips']]) for r in part])
    y,road,sh,n,u,old,edge,p,s,h,flat,spread,high,sig,slope,f,g,near=rows.T
    def dump(mask):return [int(((y==a)&(b==1)&mask).sum()) for a,b in [(1,sh),(1,y),(0,1-y),(0,road)]]
    print('shoulder, all true, false, in-false')
    for label,m in [('all',y>=0),('corroborated',(n>=3)&(old>0)),('cluster',(n>=3)&(near>=.2)),('paved',u<=2),('edge',edge>0),('margin',s>.15),('tall',high>.4),('slope',slope<.04),('uneven',sig>.015),('dense',n>=4)]:
        print(label,dump(m),dump(m&(high>0)&(old>0)&(n>=3)),dump(m&(p>.01)&(s>.1)))
    for m in [(y==1)&(sh==1),y==0,(y==0)&(road==1)]:
        print(np.quantile(rows[m,3:],[.1,.5,.9],axis=0).round(3))
