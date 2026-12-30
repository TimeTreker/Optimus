"""Validate captured modalities, traffic, label provenance and disjoint folds."""
from pathlib import Path
import numpy as np
from data_acs_v157 import OUT,WEB,read,traffic,archived
from census_acs_v157 import describe,reduce_counts
from route_acs_v153 import atomic


def run():
    records=read(WEB/'rgb.json')['records']
    assert len(records)==len({s['id'] for s in records})==42
    parts=read(WEB/'prepare.json')['split']
    assert len(set(sum(parts.values(),[])))==21
    assert len(read('/locks.json')['sites'])==6
    stats={'discarded':[x for x in records if not x['valid']]}
    for split,key,n in [('train','training',12),('tune','tune',3),('hold','held',6)]:
        rows=[]
        types=[]
        for c in traffic(split):
            folder=Path(c.e['folder'])
            obj=read(folder/'record.json')
            times=[r['sim_time_s'] for r in obj['rows']]
            assert np.max(np.diff(times))<=.15 and np.min(np.diff(times))>0
            assert c.stats['collisions']==0 and len(c.steps)==len(times)
            assert all(w.published<=s.deadline for s in c.steps for w in s.writes)
            for name in ('front','left','right','rear','lidar'):
                paths={folder/r[name] for r in c.files}
                assert len(paths)==len(times) and all(p.stat().st_size for p in paths)
            if c.stats['variant']=='queue':
                assert all(str(r['frame']) in obj['traffic'] for r in obj['rows'])
            types.append(c.stats['variant'])
            rows.append(describe(obj['rows']))
        assert types.count('clear')>=n*.66 and types.count('queue')>=n*.66,(split,types)
        stats[key]=reduce_counts(rows)
        print(key,stats[key])
        assert stats[key]['sustained_clips'] and stats[key]['launch'] and stats[key]['stopped'] and stats[key]['slow']
    atomic(WEB/'audit.json',stats)


if __name__=='__main__':
    run()
