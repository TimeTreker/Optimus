"""Compare raw V1.32 predictions against both archived V1.31 controls.

Each output record is generated after forward. The live model has no access to
the evaluation labels, archived masks or future observations.
"""
from collections import Counter
import time
import torch
from evaluate_acs_v131 import (DEST, save, read, replay, score, group_report, current_scan)
from test_acs_v132 import PUBLIC

REF = DEST/'e45'
OUT = PUBLIC/'review'
SOURCES = dict(v17='initial', initial='joint')
KEYS = 'n inside in_hit in_bad in_fp raised raised_hit raised_bad low low_bad low_hit road_gt road_tp road_union f_hit f_union long samples occ fp hit'.split()


def plan_for(group):
    if group in (4,45):
        return ('quick','validation','blind','g4')
    return ('quick',)


def stage(group,split):
    return 't'+str(group)+dict(quick='',validation='a',blind='b',g4='dev')[split]


def frame_score(tag,f,out):
    old=read(REF/tag/f'{f.index}.json')
    assert old['tag']==tag and old['frame']==f.frame and old['index']==f.index
    assert old['fresh']==(current_scan(f) is not None)
    d={k:old[k] for k in ('tag','index','frame','path','split','valid','fresh','fixed','cells')}
    for key in ('masks','heights','conflicts'):
        d[key]=dict(joint=out[key]['joint'],**{k:old[key][model] for k,model in SOURCES.items()})
    result=score(d)
    if d['valid']:
        for k,m in SOURCES.items():
            assert all(result['scores'][k].get(n,0)==old['scores'][m].get(n,0) for n in KEYS)
    return result


def examples(root,items):
    groups={k:{} for k in ('all','fresh','late')}
    for item in items:
        for row in read(root/item['tag']/'frames.json'):
            if not row['valid']: continue
            a,b=[row['scores'][k] for k in ('initial','joint')]
            for name,k,metric,focus,direction in (
                ('rescue','raised_hit','raised_hit','inside',1),('loss','raised_hit','raised_hit','inside',-1),
                ('risk','raised_bad','raised_bad','inside',-1),('bad','raised_bad','raised_bad','inside',1),
                ('gain','in_hit','road_hit','inside',1),('miss','in_hit','road_hit','inside',-1),
                ('save','in_bad','road_bad','inside',-1),('clear','in_bad','road_bad','inside',1),
                ('road','road_tp','road','road',1),('free','f_hit','free','free',1)):
                x,y=a[k],b[k]
                if focus!='inside':
                    den='road_union' if focus=='road' else 'f_union'
                    if not (a[den] and b[den]):continue
                    x/=a[den]
                    y/=b[den]
                delta=(y-x)*direction
                for clock in ('all','fresh' if row['fresh'] else 'late'):
                    if delta>groups[clock].get(name,{}).get('delta',0):
                        groups[clock][name]=dict(tag=item['tag'],frame=row['frame'],before=x,after=y,
                              fresh=row['fresh'],delta=delta,metric=metric,focus=focus)
    return groups


def evaluate(net,m,group,s,interrupt,report,checkpoint):
    rng=torch.get_rng_state()
    gpu=torch.cuda.get_rng_state()
    db={e['tag']:e for e in m['train']+m['dev']}
    results={}
    try:
        net.eval()
        for split in plan_for(group):
            archive=read(REF/(split+'.json'))
            clips=archive['clips']
            assert archive['trained']==440756
            if group==0:
                clips=[dict(c,n=30) for c in clips]
            name=stage(group,split)
            dest=OUT/name
            dest.mkdir(parents=True,exist_ok=True)
            targets=dest/'checkpoint.json'
            signature=dict(group=group,trained=s['frames'],sha=checkpoint)
            if targets.exists():
                assert read(targets)==signature
            else:
                save(targets,signature)
            total=sum(e['n'] for e in clips)
            seen=0
            report('evaluate',stage_key=name,dev_frames=0,dev_total=total)
            for item in clips:
                interrupt()
                tag=item['tag']
                folder=dest/tag
                folder.mkdir(exist_ok=True)
                if not (folder/'frames.json').exists():
                    records=[]
                    for f,pred in replay({'joint':net},'cuda',db[tag],item['n'],interrupt):
                        row=frame_score(tag,f,pred)
                        assert str(row['path'])==item['path'] and row['split']==item['split']
                        save(folder/f'{f.index}.json',row)
                        records.append({k:row[k] for k in ('tag','index','frame','path','split','valid','fresh','scores')})
                        seen+=1
                        if seen%50==0:
                            report('evaluate',stage_key=name,dev_frames=seen,dev_total=total)
                    assert len(records)==item['n']
                    save(folder/'frames.json',records)
                else:
                    assert len(read(folder/'frames.json'))==item['n']
                    seen+=item['n']
            assert seen==total
            summary=group_report(dest,name,clips,s['frames'],None)
            if group:
                for k,mapping in SOURCES.items():
                    for clock in ('all','fresh','late'):
                        assert all(summary['groups'][clock][k][n]==archive['groups'][clock][mapping][n] for n in KEYS)
            summary['examples']=examples(dest,clips)
            summary['cases']=summary['examples']['all']
            summary['controls']={'v17':'V1.31-004','initial':'V1.31-045','joint':'V1.32'}
            save(dest/(name+'.json'),summary)
            save(dest/'ready.json',signature)
            results[split]=summary['rates']
            print('EVAL',name,total,results[split]['joint'],flush=True)
    finally:
        torch.set_rng_state(rng)
        torch.cuda.set_rng_state(gpu)
        net.train()
    return results
