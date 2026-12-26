"""Causal sensor schedule and distribution of present supervision, no future samples."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from acs_staged import ROOT,WEB,read,save
from acs_v12_labels import Stream,CELLS


def profile(entry):
    torch.set_num_threads(1)
    clip=Stream(entry,1)
    data=np.zeros((entry['n'],4),dtype=np.int64)
    y=clip.supervision
    c=Counter()
    for i,f in enumerate(clip.steps):
        if not y.usable[i]: continue
        state,_,_=y.project(i,i,0)
        rt=y.transform[i,0]
        uv=(CELLS-rt[2])@rt[:2].T
        core=((uv>=(-8,-16))&(uv<(28,16))).all(1)
        fresh=any(a.source==4 and a.index==f.index for w in f.writes for a in w.items)
        c.update(n=1,lidar=int(fresh),speed=float(f.ego[0]*12))
        for pre,s in [('core',state[core]),('all',state)]:
            counts=np.bincount(s,minlength=4)
            if pre=='all':data[i]=counts
            for k,v in zip(('unknown','free','occ','outside'),counts):c[pre+k]+=int(v)
            c[pre+'missing']+=int(counts[2]==0)
            c[pre+'occ_share']+=5*counts[2]/(counts@[.016,1.,5.,.5])
    return c,data


if __name__=='__main__':
    m=read(ROOT/'manifest.json')
    ix=read(WEB/'groups-10k.json')
    assert m['locked']==6
    entries={e['tag']:e for e in m['train']}
    from acs_v17 import schedule
    result=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for g in ix['groups'][:4]:
            clips=[entries[t] for t in g['tags']]
            assert sum(t['n'] for t in clips)==10000
            items,arrays=zip(*pool.map(profile,clips))
            c=sum(items,Counter())
            epochs=schedule(clips,ix['seed']+g['id'])
            shares=[]
            empty=0
            for pair in epochs:
                for k,e,epoch,a,b in pair:
                    assert epoch==1
                    h=arrays[k][a:b].sum(0)
                    if h.sum():
                        shares.append(float(5*h[2]/(h@[.016,1.,5.,.5])))
                        empty+=int(h[2]==0)
            result.append(dict(group=len(result)+1,totals=c,clips=dict(zip(g['tags'],items)),
                windows=len(shares),empty=empty,share=float(np.mean(shares)),
                last100=float(np.mean(shares[-100:])),per_window=shares))
            save(WEB/'training-distribution.json',result)
            print('GROUP',len(result),c,flush=True)
