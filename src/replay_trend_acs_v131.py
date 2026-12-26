"""Reproduce the complete positive-road clips from two drive-trend snapshots.

This writes a new replay in the review site only after validating raw counts.
It never reads labels until the two causal networks have returned predictions.
"""
import fcntl
import sys
import torch
from evaluate_acs_v131 import replay, merge, group_report, DEST, read, save
from trend_acs_v131 import WORK, INDEX, data, start, net_for, interrupt, digest, path_for, keep, ARCHIVE

BASE = 5
MODELS = ('initial', 'joint')


def highlights(clips,folder):
    fields = [('rescue','raised_hit','inside',1), ('gain','road_hit','inside',1),
              ('risk','road_bad','inside',-1), ('road','road','road',1),
              ('bad','raised_bad','inside',1), ('false','in_fp','inside',1),
              ('loss','road_hit','inside',-1), ('gap','long','boundary',1)]
    def value(c,k):
        if k=='road':
            return c['road_tp']/c['road_union'] if c['road_union'] else None
        return c[{'road_hit':'in_hit','road_bad':'in_bad'}.get(k,k)]
    examples = {}
    for clip in clips:
        for row in read(folder/clip['tag']/'frames.json'):
            if not row['valid']:
                continue
            for key,metric,focus,sign in fields:
                a,b = [value(row['scores'][m],metric) for m in MODELS]
                if a is None or b is None:
                    continue
                delta = sign*(b-a)
                if delta>examples.get(key,{}).get('delta',0):
                    examples[key] = dict(tag=row['tag'],frame=row['frame'],metric=metric,
                                         focus=focus,delta=delta,before=a,after=b)
    return examples


@torch.no_grad()
def run(last):
    start()
    lock = (WORK/'trend.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    db,original,plan = data()
    stats = read(INDEX)
    assert stats['state']['phase']=='done'
    name = 'p'+str(last)
    target = DEST/name
    assert not target.exists()
    folder = WORK/name
    folder.mkdir(exist_ok=True)
    indices = dict(zip(MODELS,[BASE,last]))
    specs = {m:stats['rows'][str(i)] for m,i in indices.items()}
    for m,i in indices.items():
        assert specs[m]['checkpoint']==digest(path_for(i).read_bytes())
        assert 'full' in specs[m]
    nets = {m:net_for(i,plan) for m,i in indices.items()}
    clips = [e for e in original['clips'] if any(
        r['valid'] and r['scores']['joint']['inside'] for r in read(ARCHIVE/e['tag']/'frames.json'))]
    assert len(clips)==8
    for clip in clips:
        interrupt()
        tag = clip['tag']
        out = folder/tag
        out.mkdir(exist_ok=True)
        expected = {}
        for m,i in indices.items():
            saved = read(WORK/f'g{i:03d}'/(tag+'.json'))
            assert saved['limit']==clip['n'] and saved['spec']['checkpoint']==specs[m]['checkpoint']
            expected[m] = {r['i']:r for r in saved['rows']}
        if (out/'frames.json').exists():
            rows=read(out/'frames.json')
        else:
            rows=[]
            for f,pred in replay(nets,'cuda',db[tag],interrupt=interrupt):
                row=merge(f,pred,tag)
                assert str(row['path'])==clip['path'] and row['split']==clip['split']
                save(out/f'{f.index}.json',row)
                rows.append({k:row[k] for k in ('tag','index','frame','path','split','valid','fresh','scores')})
            save(out/'frames.json',rows)
        assert len(rows)==clip['n']
        for j,row in enumerate(rows):
            for m in MODELS:
                ref=expected[m].get(j)
                assert row['index']==j and row['valid']==(ref is not None)
                if ref is not None:
                    assert ref['frame']==row['frame'] and ref['fresh']==row['fresh']
                    observed=keep(row['scores'][m])
                    assert observed==ref['c'], (tag,j,m,[k for k in observed if observed[k]!=ref['c'][k]])
        print('MATCH',tag,len(rows),flush=True)
    report = group_report(folder,name,clips,specs['joint']['trained'],None)
    report['cases'] = highlights(clips,folder)
    report['checkpoints'] = indices
    for m,s in specs.items():
        c=report['groups']['all'][m]
        assert all(c[k]==v for k,v in s['road'].items() if k!='n')
    save(folder/(name+'.json'),report)
    assert not target.exists()
    folder.rename(target)
    print('PUBLISHED',name,report['cases'],flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
