"""Post-run audit of split isolation, clocks, and labels with route-level denominators."""
import csv
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from acs_staged import ROOT,WEB,read,save,digest
from reserve_acs_v117 import BASE
from evaluate_acs_v117 import decode

def xyz(e):
    import json
    data=(Path(e['folder'])/'samples.jsonl').read_bytes()
    assert digest(data)==e['sha']
    return np.array([json.loads(line)['label_pose']['xyz_m'] for line in data.splitlines()])


def main():
    manifest=read(ROOT/'manifest.json')
    p1=read('/p1.json')
    points=p1['train'][:336]+p1['cal'][:48]
    used={r['samples_sha256'] for r in points}
    ids={r['path_id'] for r in points}
    groups=read(WEB/'groups-10k.json')
    db={e['tag']:e for e in manifest['train']}
    train=[db[t] for group in groups['groups'][:4] for t in group['tags']]
    dev=manifest['dev']
    ref=train+dev
    assert len(train)==163 and sum(e['n'] for e in train)==40000
    assert groups['locked']==manifest['locked']==6
    seen={e['sha'] for e in ref}|used
    seen_ids={e['path'] for e in ref if 'path' in e}|ids
    tree=cKDTree(np.vstack([xyz(e) for e in ref]))
    root=WEB/'selective'
    for file,sha in read(root/'policy.json').items():
        assert digest(Path(file).read_bytes())==sha
    split=read(BASE/'lock.json')
    totals=Counter()
    holdout=[]
    for r in split['entries']:
        tag=r['tag']
        e=db[tag]
        assert e['sha'] not in seen and e.get('path') not in seen_ids
        assert e['sha']==r['sha'] and e['route']==r['route']
        seen.add(e['sha'])
        if 'path' in e:seen_ids.add(e['path'])
        path=xyz(e)
        overlap=(tree.query(path)[0]<10).mean()
        other=max([(q.query(path)[0]<10).mean() for q in holdout]+[0])
        assert other<.85
        holdout.append(cKDTree(path))
        print(tag,'share at 10 m',round(float(overlap),3),'with other validation routes',round(float(other),3))
        totals.update(n=len(path),old_close=int((tree.query(path)[0]<10).sum()))
    assert len(holdout)==9 and totals['n']==2654
    result=dict(total=totals,old_routes=len(ref),pretrain=len(points),checksums=True,locked=6)
    save(WEB/'separation.json',result)
    print(result)

if __name__=='__main__':main()
