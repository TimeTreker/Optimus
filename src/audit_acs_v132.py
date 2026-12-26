"""Independent offline paired counts on saved masks. Never called by the model."""
from collections import Counter, defaultdict
import sys
import numpy as np
from review_acs_v131_final import SIZES, FIELDS, mask, compare
from evaluate_acs_v132 import REF, OUT, SOURCES, stage, read, save
from test_acs_v132 import PUBLIC, ROOT
from delay_acs_v132 import relative, splat, Stream, CONFIG


def bucket():
    return defaultdict(Counter)


def count_support(group, target, raised, pred, past):
    # This is overlap of measured, offline-classified endpoints, not access
    # to hidden attention values or an assumption that objects are static.
    for name, sel in [('raised',raised),('inside',target)]:
        for level, support in [('supported',past),('other',~past)]:
            cells=sel[support[sel]]
            for key,p in pred.items():
                use=p[cells]&3
                group[level][key].update({name:len(cells),name+'_hit':int((use==2).sum()),
                                        name+'_bad':int((use==1).sum())})


def cohort(g, split, db, held, hists, paths):
    name=stage(g,split)
    src=read(REF/(split+'.json'))
    dest=OUT/name
    view=read(dest/(name+'.json')) if g else src
    if g:
        assert read(dest/'ready.json')==read(dest/'checkpoint.json')
        assert view['trained']=={4:40000,45:440756}[g]
        assert view['clips']==src['clips']
    heldout=split!='g4'
    clips=view['clips']
    assert SIZES[split]==(len(clips),sum(c['n'] for c in clips),src['groups']['all']['joint']['n'])
    results=defaultdict(bucket)
    for item in clips:
        tag=item['tag']
        readings=read(PUBLIC/'clock'/(tag+'.json'))
        steps=Stream(db[tag],0,hold=-1,drop=False,supervise=False).steps if heldout else None
        history={}
        snapshots=read((dest if g else REF)/tag/'frames.json')
        assert len(snapshots)==item['n']
        for i,r in enumerate(snapshots):
            f=tag+'/'+str(i)+'.json'
            ref=read(REF/f)
            current=read(dest/f) if g else ref
            for k in ('tag','frame','path','index','valid','fresh','split'):
                assert r[k]==ref[k]==current[k]
            assert readings[i]['frame']==r['frame'] and (readings[i]['age'][4]==75000)==r['fresh']
            assert ref['fixed']==current['fixed'] and ref['cells']==current['cells']
            if heldout:
                step=steps[i]
                if step.reset:
                    history.clear()
                for w in step.writes:
                    assert w.published<=step.deadline
                    for e in w.items:
                        if e.source==4:
                            history[e.index]=step.cap-e.cap
                history={j:step.cap-steps[j].cap for j in history if step.cap-steps[j].cap<=CONFIG['memory_us']}
            if not ref['valid']:
                continue
            for key,m in SOURCES.items():
                if g:
                    assert current['masks'][key]==ref['masks'][m]
            pairs={k:(current,k) if g else (ref,m) for k,m in SOURCES.items()}
            if g:
                pairs['joint']=(current,'joint')
            pred={k:mask(d['masks'][m]) for k,(d,m) in pairs.items()}
            stats={k:{field:d['scores'][m].get(field,0) for field in FIELDS} for k,(d,m) in pairs.items()}
            for k,(_,m) in pairs.items():
                assert all(v==r['scores'][m].get(field,0) for field,v in stats[k].items())
            truth=mask(ref['fixed'])
            changes=compare(truth,pred if g else dict(initial=pred['v17'],joint=pred['initial']),
                          ref['cells'],stats if g else dict(initial=stats['v17'],joint=stats['initial']))
            clock='fresh' if r['fresh'] else 'late'
            for key in ('all',clock):
                for b in ([results[key],held[key],paths[str(item['path'])][key]] if heldout else [results[key]]):
                    for k,v in stats.items():
                        b[k].update(v)
                    b['changes'].update(changes)
            if heldout and not r['fresh'] and stats['initial']['inside']:
                prior=np.zeros((2,20000),'f4')
                for j,elapsed in history.items():
                    if j==i or not snapshots[j]['valid']:
                        continue
                    assert 0<elapsed<=CONFIG['memory_us']
                    prev=mask(read(REF/tag/(str(j)+'.json'))['fixed'])&3
                    ids=np.flatnonzero(prev==2)
                    splat(prior,ids,prev[ids],relative(step.pose,steps[j].pose),elapsed,CONFIG['decay_us'])
                target=np.flatnonzero((truth&39)==38)
                raised=np.array([z['k'] for z in ref['cells'] if z.get('raised')],dtype=int)
                count_support(hists,target,raised,pred,prior[1]>0)
    for key in ('all','fresh','late'):
        for k,values in results[key].items():
            if k=='changes':
                continue
            source=view['groups'][key][k if g else SOURCES[k]]
            assert all(source[n]==v for n,v in values.items())
    print(split,results['all']['initial']['n'],results['late']['initial']['raised'],flush=True)
    return results


def main(g):
    assert g in (0,4,45)
    m=read(ROOT/'manifest.json')
    db={e['tag']:e for e in m['train']+m['dev']}
    held,hists=defaultdict(bucket),defaultdict(bucket)
    paths=defaultdict(lambda:defaultdict(bucket))
    results={s:cohort(g,s,db,held,hists,paths) for s in SIZES}
    for k in ('v17','initial','joint') if g else ('v17','initial'):
        c=held['late'][k]
        assert (c['n'],c['inside'],c['raised'])==(224,176,133)
        assert held['all'][k]['n']==3860
        for h,j in [('inside','inside'),('inside_hit','in_hit'),('inside_bad','in_bad'),
                    ('raised','raised'),('raised_hit','raised_hit'),('raised_bad','raised_bad')]:
            assert sum(hists[part][k][h] for part in ('supported','other'))==c[j]
    results.update(held=held,histories=hists,held_paths=paths)
    save(PUBLIC/('audit-'+str(g)+'.json'),results)
    print('VERIFIED',g,{k:dict(v['initial']) for k,v in hists.items()},flush=True)


if __name__=='__main__':
    main(int(sys.argv[1]))
