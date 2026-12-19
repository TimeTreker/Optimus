"""Read-only density strata for all aligned camera frames. No tuning on dev."""
import gzip
import json
import numpy as np

from score_lidar_alignment import VIEW,FOLDER,BIAS
from town15_fit_cache import atomic_json


def check():
    data=json.loads((VIEW/'alignment.json').read_bytes())
    assert len(data['clips'])==43 and data['frames']==9598
    bins=[0,3,10,30,60,10**6]
    raw=[]
    ids=[]
    for e in data['clips']:
        with gzip.open(FOLDER/(e['tag']+'.json.gz'),'rt') as f:
            record=json.load(f)
        assert record['tag']==e['tag'] and record['sha']==e['sha']
        for i,row in enumerate(record['rows']):
            for j,r in enumerate(zip(*row['readings'],strict=True)):
                ids.append([e['tag'],i,j,row['frame']])
                raw.append([r[0]['n'],r[0]['delta'],r[1]['delta']+BIAS[1,j],r[2]['delta']+BIAS[2,j],
                            r[1]['delta'],r[2]['delta'],r[1]['n'],r[2]['n']])
    a=np.abs(np.asarray(raw))
    assert len(a)==38392
    def summary(start,stop):
        mask=(a[:,0]>=start)&(a[:,0]<stop)
        # Stratify by the number visible under the actual coarse input for each sign.
        noisy=(a[:,6:8]>=start)&(a[:,6:8]<stop)
        residual=a[:,2:4][noisy]
        return dict(start=start,stop=stop,n=int(mask.sum()),trials=int(noisy.sum()),
                    clean=float(a[mask,1].mean()),error=float(residual.mean()),
                    better=float((residual<1).mean()),worse=float((residual>1).mean()),
                    changed=float((a[mask,1]>0).mean()),accepted=float((a[:,4:6][noisy]>0).mean()))
    cases={}
    for name,mask in dict(sparse=(a[:,6]<3),corrected=(a[:,2]<.15)&(a[:,6]>=20),
                          regression=(a[:,2]>1.15),clean_change=(a[:,1]>.5)).items():
        cases[name]=[ids[i] for i in np.flatnonzero(mask)[:10]]
    result=dict(groups=[summary(i,j) for i,j in zip(bins,bins[1:])],all=summary(0,bins[-1]),cases=cases)
    assert sum(g['n'] for g in result['groups'])==38392
    assert sum(g['trials'] for g in result['groups'])==76784
    atomic_json(VIEW/'sparsity.json',result)
    print(result['all'])


if __name__=='__main__':
    check()
