"""V5 offline gates, visualization consistency and explicit regression disclosure."""
from pathlib import Path
import shutil
import numpy as np
from score_metis_v2 import phases
from evaluate_metis_v2 import dump_clip
from prepare_metis_v4 import OUT, WEB, read, atomic_json, digest
from report_metis_v5 import ARMS, BASE
from review_metis_v4 import verify_reentry


def qualify(held, fresh, old, ci, gate):
    checks = []

    def check(label, value, threshold):
        checks.append(dict(name=label, value=value, limit=threshold, strict=False,
                           ok=bool(value >= threshold)))

    group = held['groups']
    m = group['auto']['full']
    check('路径复核 · 连接召回（%）', 100*m['successor_recall'], 100*gate['min_recall'])
    check('路径复核 · 已知连接精确率（%）', 100*m['edge_precision'], 100*gate['min_known_precision'])
    check('路径复核 · 身份保持率（%）', 100*m['stable_rate'], 100*gate['min_stability'])
    check('路径复核 · 满 1 秒正确连接', group['one_second']['full']['true_edges'], gate['first_second'])
    desc = {'f1':'车道 F1（百分点）','half':'半米命中','tp':'1 米命中','true_edges':'正确连接',
            'stable_rate':'身份保持率（百分点）'}
    for name, part in [('路径复核',held),('专家复核',fresh),('原片回放',old)]:
        g = part['groups']
        for field in gate['nondecreasing']:
            diff = g['auto']['full'][field]-g['auto']['base'][field]
            check(name+' · 连续观测变化 · '+desc[field], diff*(100 if field in ('f1','stable_rate') else 1), 0)
        for phase, label in [('blackout','全遮挡'),('one_second','满一秒'),('recovery','恢复 16 帧')]:
            a,b = g[phase]['base'], g[phase]['full']
            change = min(b['f1']-a['f1'], (b['half']-a['half'])/max(1,a['target_lanes']),
                         b['successor_recall']-a['successor_recall'])
            check(name+' · '+label+' 三项最小变化（百分点）', change*100, -gate['recovery_drop'])
    return dict(passed=all(c['ok'] for c in checks), checks=checks)


def web(steady=False, recent=False):
    import evaluate_metis_v2 as storage
    output = OUT/('linked' if recent else 'steady' if steady else '.')
    viewer = output/'viewer'
    storage.WEB = viewer
    from smooth_metis_v5 import chosen
    policy = chosen() if steady else None
    if recent:
        policy['recent'] = read(OUT/'recent.json')['best']['config']
        policy['policies'].append(digest(OUT/'recent.json'))
    if steady:
        for dataset in ('training.json','matching.json'):
            shutil.copyfile(WEB/dataset, viewer/dataset)
    held, fresh, old = (read(output/(name+'.json')) for name in ('held', 'fresh', 'original'))
    decision = read(OUT/'selection.json')
    assert decision['gate'] == read(OUT/'gate.json')['gate']
    assert decision['checkpoint'] == digest(OUT/'best.pt')
    ci = read(output/'uncertainty.json')['result']
    result = qualify(held, fresh, old, ci, decision['gate'])
    print('passed', result['passed'], [c for c in result['checks'] if not c['ok']])
    for item in (held, fresh, old):
        assert item['selection'] == digest(OUT/'selection.json')
        assert item['identity'] == digest(OUT/'identity.json')
        assert item['correction'] == digest(OUT/'correction.json')
        if steady:
            assert item['smoothing'] == policy['policies']
        fields = ('tp', 'half', 'true_edges', 'pred', 'repeated', 'switches', 'frames')
        totals = {name: {k: np.zeros(len(fields), 'i8') for k in ARMS} for name in item['groups']}
        for clip in item['clips']:
            rows = read(viewer/(clip['name']+'.json'))
            assert len(rows) == clip['length']
            events = {k: [] for k in ARMS if k != 'base'}
            reentry = {}
            for j, row in enumerate(rows):
                image = viewer/row['image']
                if not image.exists():
                    shutil.copyfile(BASE/'viewer'/row['image'], image)
                assert image.stat().st_size == (BASE/'viewer'/row['image']).stat().st_size > 0
                for mode, frame in [('auto', row), *row['blocked'].items()]:
                    phase = None if mode == 'auto' else j-int(mode)
                    assert phase is None or 0 <= phase < 36
                    if phase is not None and phase >= 20:
                        verify_reentry(frame['base'], frame['full'], reentry.setdefault(mode, ({}, {})))
                    for name in phases(phase):
                        for k in ARMS:
                            totals[name][k] += [*frame[k]['counts'], frame[k]['switch'], 1]
                    a = np.asarray([*frame['base']['counts'], frame['base']['switch']])
                    for k, changes in events.items():
                        b = np.asarray([*frame[k]['counts'], frame[k]['switch']])
                        assert len(frame[k]['p']) == b[3]
                        if (a != b).any():
                            changes.append([j, mode, *(b-a).tolist()])
            clip['events'] = events
        for name, group in item['groups'].items():
            for k in ARMS:
                assert totals[name][k].tolist() == [group[k][field] for field in fields]
    info = dict(smooth=policy,identity=read(OUT/'identity.json'), mode=read(OUT/'correction.json')['mode'],
                held=held, old=old, fresh=fresh, ci=ci, result=result,
                plan={k:decision[k] for k in ('epoch', 'gain', 'cut', 'scale')})
    atomic_json(output/'qualification.json', result)
    tmp = viewer/'review.tmp'
    shutil.copyfile(Path(__file__).with_name('metis_v5.html'), tmp)
    dump_clip('metrics', info)
    tmp.replace(viewer/'index.html')
    print('verified', [len(x['clips']) for x in (held, fresh, old)])
