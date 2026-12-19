"""Post-hoc motion error on sealed replay exports. No labels go back to the viewer or model."""
from collections import defaultdict
from pathlib import Path
import json
import sys
import numpy as np
from prepare_metis_native import inventory
from prepare_metis_horizon import WEB,ROOT
from train_metis_head_b import read,atomic_json,digest


def local_step(points):
    a=points[:-1,2]
    c,s=np.cos(a),np.sin(a)
    x,y=np.diff(points[:,:2],axis=0).T
    return np.stack([x*c+y*s,y*c-x*s],1)


def audit(phase):
    assert phase in ('full','long')
    web=WEB/phase
    assert (web/'metrics.json').is_file()
    metrics=defaultdict(list)
    for entry in inventory():
        group=entry['name']
        if group not in ('held','fresh','old'):
            continue
        file=Path(entry['folder'])/'samples.jsonl'
        assert digest(file)==entry['sha']
        rows=list(map(json.loads,file.read_text().splitlines()))
        idx={r['frame']:r['label_pose'] for r in rows}
        tag={'held':'path','fresh':'expert','old':'old'}[group]+'-'+str(entry['index'])
        path=read(web/(tag+'-aligned.json'))
        assert [r['frame'] for r in path]==entry.get('original',[r['frame'] for r in rows])
        labels=np.array([[*idx[r['frame']]['xyz_m'][:2],idx[r['frame']]['yaw_rad']] for r in path])
        truth=local_step(labels)
        err=[]
        for k in ('raw','stable'):
            obs=np.array([r['auto'][k] for r in path])/[100,100,1]
            err.append(np.linalg.norm(local_step(obs)-truth,axis=1))
        e=np.stack(err,1)
        if tag=='path-1094':
            metrics[tag]=e.tolist()
        metrics[group].extend(e.tolist())
    metrics['all']=sum([metrics[k] for k in ('held','fresh','old')],[])
    assert len(metrics['all'])==27661-130
    summary={k:dict(n=len(v),median_p95_p99_m=np.percentile(v,[50,95,99],axis=0).tolist())
             for k,v in metrics.items()}
    print('raw, stable',summary['all'])
    atomic_json(ROOT/(phase+'-display-error.json'),dict(columns=['raw','stable'],stats=summary))


if __name__=='__main__':
    audit(sys.argv[1])
