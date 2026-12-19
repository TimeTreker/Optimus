"""Validate every rendered frame against raw score totals before publishing locally."""
import shutil
from collections import Counter
from pathlib import Path
import numpy as np
from score_metis_v2 import phases
from evaluate_metis_v2 import dump_clip
from prepare_metis_v4 import OUT, WEB, PARENT, read, digest, atomic_json
from report_metis_v6 import ARMS, FIVE
import diagnose_metis_v2 as bootstrap


def check_frames(item):
    fields = ('tp','half','true_edges','pred','repeated','switches','fp_known','frames')
    totals = {name:{k:np.zeros(len(fields),'i8') for k in ARMS} for name in item['groups']}
    for clip in item['clips']:
        rows = read(WEB/(clip['name']+'.json'))
        assert len(rows)==clip['length']
        events = {k:[] for k in ARMS if k!='base'}
        for j, row in enumerate(rows):
            image = WEB/row['image']
            src = FIVE/'linked'/'viewer'/row['image']
            if not image.exists():
                shutil.copyfile(src,image)
            assert image.stat().st_size==src.stat().st_size>0
            views = [('auto',row),*row['blocked'].items()]
            if 'sweep' in row:
                views.append(('sweep',row['sweep']))
            for mode,frame in views:
                groups = ['timed'] if mode=='sweep' else phases(None if mode=='auto' else j-int(mode))
                for k in ARMS:
                    record = frame[k]
                    n = len(record['p'])
                    assert n==len(set(record['ids']))==record['counts'][3]
                    assert all(0<=a<n and 0<=b<n and a!=b for a,b in record['links'])
                    for name in groups:
                        totals[name][k] += [*record['counts'],record['switch'],len(record['wrong']),1]
                    if k!='base':
                        left = frame['base']
                        diff = np.array([*record['counts'],record['switch'],len(record['wrong'])])-np.array([*left['counts'],left['switch'],len(left['wrong'])])
                        if diff.any():
                            events[k].append([j,mode,*diff.tolist()])
        clip['events'] = events
    for key,group in item['groups'].items():
        for k in ARMS:
            assert totals[key][k].tolist()==[group[k][f] for f in fields],(key,k)


def summarize(dataset,item,failures):
    index = {clip['name']:k for k,clip in enumerate(item['clips'])}
    cases = []
    for r in read(OUT/(dataset+'-sweep.json')):
        a,b = [r['counts'][k] for k in ('base','full')]
        clip = index[('path-' if dataset=='held' else 'expert-')+str(r['index'])]
        key = r['index'],r['offset']
        u,v = a['true_edges'],b['true_edges']
        kind = 'empty' if not a['target_edges'] else ('kept' if v else 'lost') if u else ('saved' if v else 'miss')
        reason = failures.get(key,{}).get('reason')
        if dataset=='held':
            assert (reason is not None)==(kind in ('saved','miss'))
        cases.append(dict(clip=clip,at=r['offset'],frame=r['frame'],kind=kind,reason=reason,
                          before=u,after=v,target=a['target_edges'],index=r['index']))
    counts = Counter(x['kind'] for x in cases)
    reasons = Counter(x['reason'] for x in cases if x['kind']=='saved' and x['reason'])
    print(dataset,counts,reasons)
    return dict(cases=cases,totals=counts,reasons=reasons)


def web():
    import evaluate_metis_v2 as storage
    storage.WEB = WEB
    diag = read(OUT/'diagnosis.json')
    held,fresh,old = (read(OUT/(k+'.json')) for k in ('held','fresh','original'))
    decision = read(OUT/'balanced.json')
    assert decision['checkpoint']==digest(OUT/'best.pt')
    checks = []
    def watch(name,delta):
        checks.append(dict(name=name,delta=delta,ok=delta>=0))
    for tag,item in [('路径',held),('专家',fresh),('原片',old)]:
        assert item['selection']==digest(OUT/'balanced.json')
        check_frames(item)
        a,b = [item['groups']['auto'][k] for k in ('base','full')]
        for metric,label in [('tp','1 米命中'),('half','半米命中'),('true_edges','正确连接'),
                             ('repeated','减少重复'),('fp_known','减少已知误接'),('switches','减少换号'),
                             ('f1','车道 F1'),('precision','车道精确率'),('stable_rate','身份保持率'),
                             ('edge_precision','已知连接精确率')]:
            weight = -1 if label.startswith('减少') else 100 if isinstance(b[metric],float) else 1
            watch(tag+' · '+label+('（百分点）' if weight==100 else ''),weight*(b[metric]-a[metric]))
    shutil.copyfile(PARENT/'split.json',OUT/'split.json')
    bootstrap.OUT = OUT
    bootstrap.uncertainty()
    saved = {(r['index'],r['offset']):r for r in diag.pop('windows')}
    windows = {name:summarize(name,item,saved) for name,item in [('held',held),('fresh',fresh)]}
    atomic_json(OUT/'windows.json',windows)
    atomic_json(WEB/'diagnosis.json',read(OUT/'diagnosis.json'))
    atomic_json(WEB/'windows.json',windows)
    info = dict(held=held,old=old,fresh=fresh,plan={k:decision[k]['chosen']['config'] for k in ('auto','mask')},
                ci=read(OUT/'uncertainty.json')['result'],checks=checks,diagnosis=diag,windows=windows)
    atomic_json(OUT/'checks.json',checks)
    tmp = WEB/'review.tmp'
    shutil.copyfile(Path(__file__).with_name('metis_v6.html'),tmp)
    tmp.replace(WEB/'index.html')
    dump_clip('metrics',info)
    print('verified',sum(len(x['clips']) for x in (held,fresh,old)),'clips')


def add_guard(job):
    name,length = job
    guarded = read(OUT/'guard'/'viewer'/(name+'.json'))
    rows = read(WEB/(name+'.json'))
    assert len(guarded)==len(rows)==length
    events = []
    total = np.zeros(7,'i8')
    for j,(r,g) in enumerate(zip(rows,guarded)):
        assert r['frame']==g['frame'] and g['base']==r['base']
        r['guard'] = g['full']
        full,base = r['guard'],r['base']
        def values(frame):
            return np.array([*frame['counts'],frame['switch'],len(frame['wrong'])])
        total += values(full)
        diff = values(full)-values(base)
        if diff.any():
            events.append([j,'auto',*diff.tolist()])
        for mode,view in r['blocked'].items():
            assert g['blocked'][mode]['full']==view['full']
        if 'sweep' in r:
            assert g['sweep']['full']==r['sweep']['full']
    dump_clip(name,rows)
    return events,total


def compare():
    import multiprocessing as mp
    import evaluate_metis_v2 as storage
    storage.WEB = WEB
    info = read(WEB/'metrics.json')
    cfg = OUT/'guard'/'policy.json'
    assert read(cfg)['policy']==digest(OUT/'balanced.json')
    info['plan']['guard'] = read(cfg)['chosen']['config']
    with mp.get_context('fork').Pool(10) as pool:
        for key,folder in [('held','held'),('fresh','fresh'),('old','original')]:
            item = info[key]
            other = read(OUT/'guard'/(folder+'.json'))
            assert other['selection']==digest(cfg)
            total = np.zeros(7,'i8')
            jobs = [(c['name'],c['length']) for c in item['clips']]
            for c,(events,counts) in zip(item['clips'],pool.imap(add_guard,jobs),strict=True):
                total += counts
                c['events']['guard'] = events+[e for e in c['events']['full'] if e[1]!='auto']
            for k,row in item['groups'].items():
                if k!='auto':
                    assert row['full']==other['groups'][k]['full']
                row['guard'] = other['groups'][k]['full']
            metrics = item['groups']['auto']['guard']
            assert total.tolist()==[metrics[k] for k in ('tp','half','true_edges','pred','repeated','switches','fp_known')]
            print('verified guard',key,total.tolist())
    shutil.copyfile(PARENT/'split.json',OUT/'guard'/'split.json')
    bootstrap.OUT = OUT/'guard'
    bootstrap.uncertainty()
    info['guardCI'] = read(OUT/'guard'/'uncertainty.json')['result']
    dump_clip('metrics',info)
    temp = WEB/'guard.tmp'
    shutil.copyfile(Path(__file__).with_name('metis_v6.html'),temp)
    temp.replace(WEB/'index.html')


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['compare']:
        compare()
    else:
        web()
