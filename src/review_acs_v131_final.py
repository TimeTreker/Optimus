"""Read-only paired audit of the final V1.31 GPU replays, outside the trainer.

Run 'check' against the recorded 40k snapshot before the final reports exist.
'final' reads matching 004/045 outputs made in the same replay pass. No reranking.
"""
from collections import Counter, defaultdict
from pathlib import Path
import base64
import hashlib
import json
import sys

import cv2
import numpy as np

RUN = Path('/job')
WEB = RUN / 'web'
OLD = WEB / 'review/g4'
NEW = WEB / 'review/e45'
SIZES = {'validation': (9, 2654, 2630), 'blind': (3, 1240, 1230), 'g4': (43, 9598, 9555)}
FIELDS = ('n inside in_bad in_hit in_fp raised raised_hit raised_bad low low_hit low_bad '
          'f_hit f_union road_gt road_tp road_union long samples occ hit fp known abstain').split()
MODELS = ('initial', 'joint')


def read(p):
    return json.loads(p.read_bytes())


def mask(data):
    a = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), 0)
    assert a.shape == (200, 100)
    return a[::-1, ::-1].reshape(-1)


def compare(t, pred, cells, stats):
    # Verify the principal metrics independently of the original scorer.
    core = (t & 32) != 0
    road = core & ((t & 4) != 0)
    valid = core & ((t & 3) != 0)
    free = valid & ((t & 3) == 1)
    inside = road & ((t & 3) == 2)
    raised = np.array([r['k'] for r in cells if r.get('raised')], dtype=int)
    assert inside[raised].all() and len(set(raised)) == len(raised)
    changes = Counter()
    for m, p in pred.items():
        occ = (p & 3) == 2
        clear = (p & 3) == 1
        seen = core & ((p & 4) != 0)
        result = dict(inside=inside.sum(), in_bad=clear[inside].sum(), in_hit=occ[inside].sum(),
                      in_fp=(occ & road & valid & ~inside).sum(), raised=len(raised),
                      raised_bad=clear[raised].sum(), raised_hit=occ[raised].sum(),
                      f_hit=(clear & free).sum(), f_union=((clear | free) & valid).sum(),
                      road_gt=road.sum(), road_union=(seen | road).sum(), road_tp=(seen & road).sum())
        for k,v in result.items():
            assert stats[m].get(k,0) == v, (m,k,v,stats[m].get(k))
    for name, index in [('in',inside),('raised',raised)]:
        a,b = [pred[m][index] & 3 for m in MODELS]
        changes[name+'_frames'] = int(len(a)>0)
        for label, code in [('bad',1),('hit',2)]:
            before, after = a==code, b==code
            for key, how in [('added',~before & after), ('removed',before & ~after)]:
                changes[f'{name}_{label}_{key}'] = int(how.sum())
                changes[f'{name}_{label}_{key}_frames'] = int(how.any())
            changes[f'{name}_{label}_persistent'] = int((before & after).sum())
        changes[name+'_hit_to_free'] = int(((a==2) & (b==1)).sum())
    return changes


def empty():
    return dict(initial=Counter(), joint=Counter(), transitions=Counter(), cases={})


def add(bucket, counts, changes, meta):
    for m in MODELS:
        bucket[m].update(counts[m])
    bucket['transitions'].update(changes)
    a,b = [counts[m] for m in MODELS]
    for key,k,metric,sign,task in (
            ('bad','raised_bad','raised_bad',1,'inside'),('risk','raised_bad','raised_bad',-1,'inside'),
            ('rescue','raised_hit','raised_hit',1,'inside'),('loss','raised_hit','raised_hit',-1,'inside'),
            ('gain','in_hit','road_hit',1,'inside'),('miss','in_hit','road_hit',-1,'inside'),
            ('clear','in_bad','road_bad',1,'inside'),('save','in_bad','road_bad',-1,'inside'),
            ('road','road_tp','road',1,'road'),('free','f_hit','free',1,'free')):
        u,v = a[k], b[k]
        if task in ('free','road'):
            den = 'f_union' if task=='free' else 'road_union'
            if not a[den] or not b[den]:
                continue
            u, v = u/a[den], v/b[den]
        delta = sign*(v-u)
        if delta>bucket['cases'].get(key,{}).get('delta',0):
            bucket['cases'][key] = dict(**meta, before=u, after=v, delta=delta, metric=metric, focus=task)


def cohort(split, check, parts, combined, diff):
    folder = OLD if check else NEW
    saved = read(OLD/(split+'.json'))
    if not check:
        assert read(NEW/(split+'-done.json'))['trained']==440756
    report = read(folder/(split+'.json'))
    assert saved['clips']==report['clips'] and saved['trained']==40000
    assert check or report['trained']==440756
    clips = report['clips']
    assert (len(clips), sum(c['n'] for c in clips),report['groups']['all']['joint']['n'])==SIZES[split]
    groups,paths = defaultdict(empty),{}
    for e in clips:
        tag=e['tag']
        path=paths.setdefault(e['path'],defaultdict(empty))
        snapshots=read(folder/tag/'frames.json')
        assert len(snapshots)==e['n']
        indices=set(parts[tag])
        for i,frame in enumerate(snapshots):
            fname=Path(tag)/(str(i)+'.json')
            old=read(OLD/fname)
            new=old if check else read(NEW/fname)
            assert old['index']==i and old['tag']==tag
            for k in ('index','tag','frame','split','path','valid','fresh'):
                assert old[k]==new[k]==frame[k]
            assert old['fixed']==new['fixed'] and old['cells']==new['cells']
            if not old['valid']:
                continue
            stats={m:{k:new['scores'][m].get(k,0) for k in FIELDS} for m in MODELS}
            assert all(stats[m][k]==frame['scores'][m].get(k,0) for k in FIELDS for m in MODELS)
            pred={m:mask(new['masks'][m]) for m in MODELS}
            if not check and old['masks']['joint']!=new['masks']['initial']:
                diff[split]+=int((mask(old['masks']['joint'])!=pred['initial']).sum())
            changes=compare(mask(new['fixed']),pred,new['cells'],stats)
            clock='fresh' if new['fresh'] else 'late'
            distance='far' if i in indices else 'near'
            meta=dict(split=split,tag=tag,frame=new['frame'],fresh=new['fresh'])
            for key in ('all',clock,distance):
                add(groups[key],stats,changes,meta)
                if split!='g4':
                    add(combined[key],stats,changes,meta)
            for key in ('all',clock):
                add(path[key],stats,changes,meta)
    for key,group in groups.items():
        if key in ('all','fresh','late') or not check:
            for m in MODELS:
                assert all(group[m][k]==report['groups'][key][m].get(k,0) for k in FIELDS)
    print(split,[(k,groups[k]['joint']['n'],groups[k]['joint']['raised']) for k in ('all','late')],flush=True)
    return dict(groups=groups,paths=paths)


def run(check):
    cv2.setNumThreads(1)
    plan=read(RUN/'extended/plan.json')
    tags=[t for g in plan['groups'] for t in g['tags']]
    assert plan['isolated']==6 and len(tags)==len(set(tags))==1798
    samples={s:{c['tag'] for c in read(OLD/(s+'.json'))['clips']} for s in SIZES}
    assert samples['validation'] | samples['blind']==set(plan['reserved'])
    assert len(set.union(*samples.values()))==55 and not set(tags).intersection(set.union(*samples.values()))
    assert not set(tags).intersection(plan['excluded'])
    a,b = read(WEB/'live.json'),read(WEB/'extended-live.json')
    assert all(a[k]==b[k] for k in ('rates','params','loss_weights','arch','scheme'))
    if not check:
        assert b['phase']=='done' and b['closed']==45 and b['trained']==440756
        assert len(read(WEB/'extended-results.json'))==41
    parts=read(RUN/'extended/separate.json')
    combined, diff=defaultdict(empty),Counter()
    result={s:cohort(s,check,parts,combined,diff) for s in SIZES}
    result['held']=dict(groups=combined)
    summary=combined['all']
    base=summary['joint' if check else 'initial']
    assert (base['n'],base['inside'],base['raised'])==(3860,2995,2240)
    assert combined['late']['joint']['n']==224
    if check:
        assert (base['in_bad'],base['in_hit'],base['raised_bad'],base['raised_hit'])==(254,2696,44,2169)
    else:
        result['meta']=dict(baseline_changed_cells=diff,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                            trained=b['trained'],steps=b['steps'],version=b['arch'],weights=b['loss_weights'])
        for key in ('all','late','fresh'):
            g=combined[key]
            for name,den in [('in','inside'),('raised','raised')]:
                for metric in ('hit','bad'):
                    label=f'{name}_{metric}'
                    t=g['transitions']
                    assert g['initial'][den]==g['joint'][den]
                    assert g['initial'][label]+t[label+'_added']-t[label+'_removed']==g['joint'][label]
        out=Path('/output/paired.json')
        tmp=out.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,allow_nan=False,ensure_ascii=False))
        tmp.replace(out)
    print('PASS',dict(diff),flush=True)


if __name__=='__main__':
    assert sys.argv[1] in ('check','final')
    run(sys.argv[1]=='check')
