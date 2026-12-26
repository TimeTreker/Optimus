"""Aggregate same-cell corrections by provenance. Read-only post-inference audit."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from collections import Counter,defaultdict
import csv
import cv2
from acs_v111_review import decode
from acs_staged import WEB,save,read
from audit_acs_v114 import zones
from evaluate_acs_v116 import OLD

ROOT=WEB/'protected'


def audit(tag):
    rows=read(ROOT/'g4'/tag/'frames.json')
    source=read(OLD.parent/'areas'/(tag+'.json'))
    out=defaultdict(Counter)
    for r in rows:
        if not r['valid']:continue
        s=r['scores']['trial']
        if not sum(s[k] for k in ('added_true','added_false','removed_true','removed_false','removed_unknown','added_unknown')):continue
        i=r['index']
        d=read(ROOT/'g4'/tag/(str(i)+'.json'))
        assert r['frame']==d['frame']==source[i][0]
        t=decode(d['fixed'])
        land=decode(source[i][1])
        masks=zones(t)
        for j,h,flat,rise,p,a,b in d['evidence']:
            y=t[j]&3
            if not t[j]&32:continue
            terrain=['else','sidewalk','shoulder','driving-parking','road','else'][land[j]]
            area='focus' if masks[0][j] else 'rim' if masks[1][j] else 'far'
            kind='add' if b==2 else 'remove'
            key=kind+('_unknown' if not y else '_tp' if y==2 else '_fp')
            hist=kind+('_rise' if rise else '_flat' if flat else '_no_prior_match')
            for zone in ('all',terrain,area,'path-'+str(r['path']),hist):
                out[zone][key]+=1
    return out


def main():
    cv2.setNumThreads(1)
    summary=read(ROOT/'final.json')
    counts=defaultdict(Counter)
    tags=[v['tag'] for v in summary['clips']]
    with ProcessPoolExecutor(max_workers=6,mp_context=get_context('fork')) as pool:
        for part in pool.map(audit,tags):
            for k,c in part.items():counts[k].update(c)
    a,b=summary['groups']['all']['previous'],summary['groups']['all']['trial']
    all_=counts['all']
    for name,label in [('tp','hit'),('fp','fp'),('unknown','unknown')]:
        assert b[label]-a[label]==all_['add_'+name]-all_['remove_'+name]
    for zone in ('focus','rim','far'):
        for n in ('tp','fp'):
            k=zone+'_'+n
            assert b[k]-a[k]==counts[zone]['add_'+n]-counts[zone]['remove_'+n]
    print({k:v for k,v in counts.items() if not k.startswith('path')},flush=True)
    save(ROOT/'corrections.json',counts)
    for i in range(1,5):
        with (ROOT/f'g{i}/frames.csv').open() as f:
            reader=csv.DictReader(f)
            assert len(set(reader.fieldnames))==len(reader.fieldnames)
            assert sum(1 for r in reader)==6*(9555 if i==4 else 1344)
    print('PASS',len(tags),'clips')


if __name__=='__main__':main()
