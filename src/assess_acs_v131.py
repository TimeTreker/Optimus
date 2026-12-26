"""Read-only checks for road obstacle counts. Does not participate in training."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from evaluate_acs_v131 import WEB, ROOT, read, save, decode, DEST
from intermediate_acs_v131 import pool

FIELDS = ('n', 'inside', 'in_hit', 'in_bad', 'in_fp', 'raised', 'raised_hit', 'raised_bad',
          'low', 'low_hit', 'low_bad', 'road_gt', 'road_tp', 'road_union', 'f_hit', 'f_union',
          'hit', 'occ', 'fp', 'bad', 'abstain', 'known', 'long', 'samples')


def audit_report(folder, name):
    source = DEST / folder
    report = read(source / (name + '.json'))
    sums = Counter()
    tags = set()
    for clip in report['clips']:
        tag = clip['tag']
        assert tag not in tags
        tags.add(tag)
        for i in range(clip['n']):
            d = read(source / tag / f'{i}.json')
            assert d['index'] == i and d['tag'] == tag
            if not d['valid']:
                continue
            truth = decode(d['fixed'])
            road = ((truth & 32) > 0) & ((truth & 4) > 0)
            occupied = road & ((truth & 3) == 2)
            k = np.array([z['k'] for z in d['cells'] if z.get('raised')], dtype=int)
            assert len(set(k)) == len(k) and occupied[k].all()
            sums.update(n=1, inside=int(occupied.sum()), raised=len(k), positive_frames=int(len(k)>0))
            for model in ('initial', 'joint', 'v17'):
                state = decode(d['masks'][model]) & 3
                c = d['scores'][model]
                assert c['inside'] == int(occupied.sum()) and c['raised'] == len(k)
                for field, value in [('hit', 2), ('bad', 1)]:
                    assert c['in_'+field] == int((state[occupied] == value).sum())
                    assert c['raised_'+field] == int((state[k] == value).sum())
                    sums[model + '_' + field] += int((state[k] == value).sum())
    for model, counts in report['groups']['all'].items():
        assert all(sums[k] == counts[k] for k in ('n', 'inside', 'raised'))
        assert all(sums[model+'_'+k] == counts['raised_'+k] for k in ('hit', 'bad'))
    print(folder, name, dict(sums), flush=True)
    return tags, sums


def paired():
    report = read(WEB / 'scale-checks.json')
    result = {}
    archive = read(PRIOR_DEV)
    tags = [c['tag'] for c in archive['clips']]
    assert len(tags) == len(set(tags)) == 43
    for group in ('4', '5'):
        full = report['full'][group]
        base = ROOT / 'scale-checks' / ('g'+group)
        assert read(base / 'spec.json') == full['source']
        rows = [read(base / (t+'.json')) for t in tags]
        assert tags == [r['tag'] for r in rows]
        assert all(r['frames']==e['n'] for r, e in zip(rows, archive['clips'], strict=True))
        stats = pool(rows)
        assert all(stats[k] == full[k] for k in ('metrics', 'losses', 'valid', 'occupied', 'false_free'))
        counts = Counter()
        for r in rows:
            counts.update(r['counts'])
        c = {k:counts[k] for k in FIELDS}
        assert all(c[k] == archive['groups']['all']['joint'][k] for k in (
            'n', 'known', 'inside', 'raised', 'low', 'road_gt', 'occ', 'samples'))
        result[group] = c
        print(group, c, flush=True)
    save(WEB / 'road-checks-pair.json', result)


PRIOR_DEV = DEST / 'g4/g4.json'
if __name__ == '__main__':
    if sys.argv[1] == 'pair':
        paired()
    else:
        seen = set()
        summary = {}
        for split in ('validation','blind','g4'):
            unique, sums = audit_report('g4', split)
            assert not seen.intersection(unique)
            seen.update(unique)
            summary[split] = sums
        assert len(seen)==55
        save(WEB / 'road-checks-g4.json', summary)
