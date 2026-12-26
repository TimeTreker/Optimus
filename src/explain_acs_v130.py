"""Offline diagnostic only. Partition the 42 previous misses using frozen V1.30 thresholds."""
from collections import Counter
import csv
import numpy as np
import torch
from evaluate_acs_v130 import WEB,CACHE,cache,SNAP,checkpoint,decide,read,save,decode


def main():
    torch.set_num_threads(1)
    net,_=checkpoint(SNAP/'group-004.pt')
    db=read(CACHE/'index.json')['items']
    changes=read(WEB/'comparison.json')['resolved']
    out=[]
    for tag in sorted({x['tag'] for x in changes}):
        block=cache(db[tag])
        for r in (x for x in changes if x['tag']==tag):
            i=r['index']
            a,b=block['offsets'][i:i+2]
            keys=block['key'][a:b].astype(int)
            feats=block['x'][a:b].astype('f4')
            y=read(WEB/'review/g4'/tag/f'{i}.json')
            base=decode(y['masks']['v17'])
            assert not y['fresh'] and base[r['key']]&3==r['v17']
            row=dict(r,mem_same=0,mem_near=0,p_occ=None,p_free=None,flat_recent=0,paired=0,reason='no_candidate')
            indices=np.flatnonzero(keys==r['key'])
            if len(indices):
                j=indices.item()
                with torch.no_grad():scores=net(torch.from_numpy(feats)).sigmoid().numpy()
                assert decide(base,keys,feats,scores)[-1,j]==r['v30']
                x=feats[j]
                v=x[:50].reshape(5,10)
                p,f=scores[-1,j]
                pair=x[55]>.5 and x[60]<.20
                recent=bool(v[:2,1].any())
                flat=bool(v[:2,5].any()) and not recent
                count=int((v[:,1]>0).sum());near=int((v[:,8]>0).sum())
                adj=near>=3 and x[50]>.5 and pair and (v[:,8]>=2).sum()>=2
                strong=count>=2 and (recent or pair) and not flat
                if r['v30']==2:reason='restored'
                elif r['v30']==0:reason='withdrawn'
                elif r['v17']==3:
                    reason='offroad_support' if not strong else 'offroad_score' if p<.93 else 'offroad_veto'
                elif flat:reason='flat_conflict'
                elif not (strong or adj or (count>=1 and near>=3 and x[50]>.5)):reason='weak_support'
                elif p<.30:reason='low_occupancy_score'
                elif f>=.55:reason='high_free_score'
                else:raise AssertionError(r)
                row.update(mem_same=count,mem_near=near,p_occ=round(float(p),5),p_free=round(float(f),5),
                           flat_recent=int(flat),paired=int(pair),reason=reason)
            out.append(row)
    with (WEB/'audit/decisions.csv').open('w') as file:
        w=csv.DictWriter(file,fieldnames=list(out[0]))
        w.writeheader();w.writerows(out)
    groups={name:Counter(r['reason'] for r in out if r['v17']==k) for name,k in [('free',1),('outside',3)]}
    print(groups)
    save(WEB/'audit/decisions.json',dict(rows=out,groups=groups))


if __name__=='__main__':main()
