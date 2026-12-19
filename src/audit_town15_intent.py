"""Read-only goal audit. The old projection is only for the historical comparison."""
from pathlib import Path
from multiprocessing import Pool
import math
import numpy as np
from acs_native_data import ROOT, read, digest, gps, load, intent, save
from town15_intent import PROTOCOL, TOWN_SHA, mission, town


def legacy(meta, rows):
    if meta['route'].get('anchors'):
        return intent(meta, rows)
    path = np.asarray(meta['site']['path'])[:, :2]
    path = path[np.unique(np.r_[np.arange(0, len(path), 9), len(path)-1])]
    j = 1
    goals = []
    for r in rows:
        source = gps(r['gnss'])
        while j < len(path)-1 and np.linalg.norm(path[j]-source) < 7.:
            j += 1
        yaw = r['imu']['compass_rad']-math.pi/2
        dx, dy = path[j]-source
        c, s = math.cos(yaw), math.sin(yaw)
        goals.append([(dx*c+dy*s)/40., (dx*s-dy*c)/40., math.hypot(dx,dy)/40., 0., 0., 0.])
    return np.clip(np.asarray(goals, 'f4'), -2., 2.)


def paired(e):
    rows, meta = load(e)
    assert digest((Path(e['folder'])/'manifest.json').read_bytes()) == e['sha_meta']
    assert bool(meta['route'].get('anchors')) == (e['name']=='expert')
    before, after = legacy(meta,rows), intent(meta,rows)
    if not meta['route'].get('anchors'):
        assert not np.array_equal(before,after), 'Run this audit with the fixed intent()'
    assert np.isfinite(after).all() and np.array_equal(before[:,3:],after[:,3:])
    return before, after


def audit(e):
    a, b = paired(e)
    return e['name'], np.column_stack([a[:,0], a[:,2], b[:,0], b[:,2], (a!=b).any(1)])


def main():
    m = read(ROOT/'manifest.json')
    assert m['locked']==6 and read('/out/inventory.json')['map_sha256']==TOWN_SHA
    groups = {k:[] for k in ('scale','expert','dev')}
    town()  # Cached, read-only map shared by forked workers.
    with Pool(8) as pool:
        for k, x in pool.imap(audit, m['dev']+m['train'], chunksize=4):
            groups[k].append(x)
    result = dict(protocol=PROTOCOL, map_sha=TOWN_SHA, locked=m['locked'],
                  manifest=digest((ROOT/'manifest.json').read_bytes()), groups={})
    for k, group in groups.items():
        x = np.vstack(group)
        assert len(x)==m['counts'][k]['n']
        item = dict(n=len(x), clips=len(group), changed=int(x[:,4].sum()))
        for j, key in [(0,'before'),(2,'after')]:
            item[key] = dict(behind=int((x[:,j]<0).sum()), clipped=int((x[:,j+1]>=2).sum()),
                             median=float(np.median(x[:,j+1])*40))
        print(k, item, flush=True)
        result['groups'][k] = item
    assert result['groups']['expert']['changed']==0
    save(ROOT/'web/nav-v1/audit.json',result)


if __name__=='__main__':
    main()
