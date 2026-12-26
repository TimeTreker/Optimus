"""Check data served by the V1.11 viewer with no outside network."""
from collections import Counter,defaultdict
from urllib.request import urlopen
import json
import csv,io
import cv2
from check_acs_v110_results import unpack


def get(path):
    with urlopen('http://127.0.0.1:8000/'+path,timeout=10) as r:
        assert r.status==200
        return r.read()


def data(path):
    return json.loads(get('log/'+path+'.json'))


def audit():
    assert 'V1.11' in get('').decode()
    rows=list(csv.DictReader(io.StringIO(get('log/metrics.csv').decode())))
    assert len(rows)==9000
    models=defaultdict(list)
    for row in rows:models[row['model']].append(row)
    assert len(models)==10
    for name,group in models.items():
        tag=('locked4' if name=='V1.10-locked' else 'scaled4' if 'scaled' in name
            else ('thin' if 'thin' in name else 'trial')+name[-1])
        q=data(tag+'/complete')
        t=q['results']['overall']
        ext=(data('reference')['scores'] if tag=='locked4' else q['extra'])['overall']
        assert len({(v['frame'],v['route']) for v in group})==len(group)==900
        for key,col in [('road_hit','road_hits'),('road_fp','road_fp'),('road_bad','road_as_free'),
                        ('samples','edge_samples'),('gap','edge_gap'),('long','edge_long_gap')]:
            assert sum(int(v[col]) for v in group)==ext[key]
        for key,col in [('hits','hits'),('fp','fp'),('false_free_count','as_free')]:
            assert sum(int(v[col]) for v in group)==t['all'][key]
        for k,a,b in [('road','road_intersection_m2','road_union_m2'),
                      ('road_coverage','road_intersection_m2','road_gt_m2'),('boundary','edge_tp','edge_union')]:
            assert abs(sum(float(v[a]) for v in group)/sum(float(v[b]) for v in group)-t[k])<1e-8
    print('verified 10 configurations, 9000 CSV rows',flush=True)
    brief=data('training_replay/summary')
    cases=data('train-cases')
    assert len(brief['tags'])==11
    labels={v['tag']:v['rows'] for v in cases['clips']}
    sums=Counter()
    for example in brief['examples']:
        tag=example['tag']
        i=example['index']
        frame=example['frame']
        a,b=[data(f'training_replay/{k}/{tag}/{i}') for k in ['old','new']]
        assert a['truth']==b['truth'] and frame==a['frame']==b['frame']
        t,x,y=[unpack(d)[::-1,::-1].reshape(-1) for d in (a['truth'],a['pred'],b['pred'])]
        assert not ((x^y)&20).any()
        for cell in [e for e in labels[tag] if e['index']==i]:
            k=cell['k']
            assert t[k]&39==38 and .30<=cell['h']<=2.9
            sums.update(n=1,old_hit=int(x[k]&3==2),new_hit=int(y[k]&3==2),old_bad=int(x[k]&3==1),new_bad=int(y[k]&3==1))
    assert all(brief['counts']['all'][k]==v for k,v in sums.items()) and sums['n']==1036
    print('verified all natural examples',sums,flush=True)
    stress=data('stress')
    assert sum(x['n'] for x in stress['rows'])==stress['counts']['n']
    for k in ['base','trial']:
        for n in ('0','10','35','60'):assert sum(x[k+n] for x in stress['rows'])==stress['counts'][k+n]
    print('verified independent height control',flush=True)
    for src,dst in [('scaled4','memory4'),('training_replay/new','training_replay/memory')]:
        revised=data(dst+'/frames')
        prev=data(src+'/frames')
        proof=data(dst+'/complete')
        stats=proof['bridge']['overall']
        assert len(prev)==len(revised)
        got=Counter()
        for r,o in zip(revised,prev):
            tag,i=r['tag'],r['index']
            assert (o['tag'],o['index'],o['frame'])==(tag,i,r['frame'])
            h=r.get('history')
            if not h or not h['added']:
                assert o.get('spatial',{})==r['spatial']
                continue
            assert not r['fresh'] and h['source']<r['frame'] and 0<h['age_us']<=225000
            a,b=[data(f'{k}/{tag}/{i}') for k in [src,dst]]
            assert a['truth']==b['truth']
            t,x,y=[unpack(d)[::-1,::-1].reshape(-1) for d in (a['truth'],a['pred'],b['pred'])]
            delta=x!=y
            assert sorted(h['added'])==delta.nonzero()[0].tolist()
            assert not ((x^y)&60).any() and ((y[delta]&3)==2).all()
            core=delta&((t&32)>0)
            got.update(added=int(core.sum()),unknown=int((core&((t&3)==0)).sum()),
                       extra_fp=int((core&((t&4)>0)&((t&3)!=0)&((t&3)!=2)).sum()))
            if dst.startswith('training_replay'):
                for z in labels[tag]:
                    k=z['k']
                    if z['index']==i and delta[k]:
                        got.update(hit=1,bad=int((x[k]&3)==1))
        assert got['added']==stats['added'] and got['unknown']==stats['unknown']
        assert got['extra_fp']==stats['road_fp_new']-stats['road_fp_old']
        if 'n' in stats:
            assert got['hit']==stats['hits']-stats['before'] and got['bad']==stats['before_bad']-stats['bad']
        print('verified history',dst,got,flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    audit()
