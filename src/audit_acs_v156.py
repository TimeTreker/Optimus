"""Validate real sensor files, split integrity and label continuity in Docker."""
from pathlib import Path
import numpy as np
from data_acs_v156 import N, OUT, WEB, ANCHOR, PREVIOUS, OLD, fresh, read
from route_acs_v153 import atomic
from scipy.spatial import cKDTree


def run():
    sites=read(OUT/'corridors.json')
    hold=[s for s in sites if s['split']=='hold']
    train=[s for s in sites if s['split']=='train']
    assert len(hold)==6 and len(train)==12 and len(set(s['path_id'] for s in sites))==18
    assert min(s['guard'] for s in sites)>=75 and len(read('/locks.json')['sites'])==6
    prev=read(ANCHOR/'corridors.json')+read(PREVIOUS/'corridors.json')
    old={e['tag'] for e in read(OLD/'routes.json')['train']}
    assert not old.intersection(s['tag'] for s in sites)
    assert not {s['tag'] for s in hold}.intersection(s['tag'] for s in prev if s['split']=='train')
    avoid=cKDTree(np.concatenate([np.asarray(s['road'])[:,:2] for s in prev if s['split']=='hold']))
    dist=min(float(avoid.query(np.asarray(s['road'])[:,:2])[0].min()) for s in train)
    assert dist>=78
    stats=dict(separation=dist,clips=[],counts={})
    for split in ('train','hold'):
        group=list(fresh(split))
        for c in group:
            n=len(c.steps)
            assert n>=164 and c.valid[:N].all()
            for key in ['front','left','right','rear','lidar']:
                fs=[Path(c.e['folder'])/r[key] for r in c.files]
                assert len(set(fs))==n and all(p.stat().st_size>0 for p in fs)
            assert all(w.published<=s.deadline for s in c.steps for w in s.writes)
            stats['clips'].append(dict(**c.stats,frames=N,low=sum(float(s.ego[0])*12<.45 for s in c.steps[:N])))
        stats['counts'][split]=dict(valid=len(group),frames=sum(c.stats['n'] for c in group),usable=len(group)*N,
             launch=sum(c.stats['variant']=='launch' for c in group))
        assert len(group)>=(16 if split=='train' else 8)
    atomic(WEB/'audit.json',stats)
    print(stats['counts'])


if __name__=='__main__':
    run()
