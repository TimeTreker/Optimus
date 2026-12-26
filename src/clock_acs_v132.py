"""Export sensor age diagnostics from the original validation publication clock."""
from collections import Counter
from acs_v12_labels import Stream
from acs_native_stream import DEADLINE
from evaluate_acs_v132 import REF, read, save
from test_acs_v132 import ROOT, PUBLIC


def observations(clip):
    # Availability of a scan is not proof that a given cell used that scan.
    newest=[None]*5
    for f in clip.steps:
        if f.reset:
            newest=[None]*5
        for w in f.writes:
            assert w.published<=f.deadline
            for e in w.items:
                assert e.cap<=w.cutoff and e.index<=f.index
                m=e.source
                if newest[m] is None or newest[m][0]<e.cap:
                    newest[m]=e.cap,w.published
        age=[None if e is None else int(f.deadline-e[0]) for e in newest]
        assert f.deadline-f.cap==DEADLINE
        yield dict(frame=f.frame,age=age,wait=[None if e is None else int(e[1]-e[0]) for e in newest])


def main():
    m=read(ROOT/'manifest.json')
    db={e['tag']:e for e in m['dev']+m['train']}
    saved=set()
    for split in ('validation','blind','g4','quick'):
        counts=Counter()
        for item in read(REF/(split+'.json'))['clips']:
            t=item['tag']
            dest=PUBLIC/'clock'/(t+'.json')
            if t not in saved:
                clock=list(observations(Stream(db[t],0,hold=-1,drop=False,supervise=False)))
                dest.parent.mkdir(parents=True,exist_ok=True)
                save(dest,clock)
                saved.add(t)
            else:
                clock=read(dest)
            rows=read(REF/t/'frames.json')
            for r,d in zip(rows[:item['n']],clock[:item['n']],strict=True):
                assert d['frame']==r['frame'] and (d['age'][4]==DEADLINE)==r['fresh']
                if r['valid']:
                    counts[d['age'][4]]+=1
        print(split,sum(counts.values()),counts.most_common(12),flush=True)


if __name__=='__main__':
    main()
