"""Offline research promotion criteria. No driving or planning decision is made here."""
from pathlib import Path
import shutil
from score_metis_v2 import phases
import numpy as np
from evaluate_metis_v2 import dump_clip
from prepare_metis_v4 import OUT, WEB, read, atomic_json, digest
from report_metis_v4 import ARMS


def qualify(held, fresh, old, ci, gate):
    checks = []

    def check(label, value, threshold, strict=False):
        checks.append(dict(name=label, value=value, limit=threshold, strict=strict,
                           ok=bool(value > threshold if strict else value >= threshold)))

    h = held['groups']
    b, v = h['auto']['base'], h['auto']['full']
    check('路径复核 · 车道 F1（%）', 100*v['f1'], 100*gate['f1'])
    check('F1 增幅的 95% 区间下限（百分点）', ci['f1']['ci_pp'][0], gate['minCI'], True)
    check('路径复核 · 半米命中变化', v['half']-b['half'], gate['half_delta'])
    check('路径复核 · 正确连接变化', v['true_edges']-b['true_edges'], gate['link_delta'])
    check('路径复核 · 连接精确率（%）', 100*v['edge_precision'], 100*gate['known_precision'])
    check('路径复核 · 身份保持率（%）', 100*v['stable_rate'], 100*gate['stability'])
    check('路径复核 · 满 1 秒车道命中', h['one_second']['full']['tp'],
          gate['blackout_min_tp_at_one_second'])
    for name, sample in [('路径复核', held), ('专家复核', fresh), ('原片回放', old)]:
        groups = sample['groups']
        a, b = groups['auto']['base'], groups['auto']['full']
        if sample is not held:
            check(name+' · 车道 F1 变化（百分点）', 100*(b['f1']-a['f1']), gate['independent_f1_delta'])
            decline = min((b['half']-a['half'])/a['target_lanes'], b['successor_recall']-a['successor_recall'])
            check(name+' · 连续观测召回变化下限（百分点）', 100*decline, -gate['independent_recall_tolerance_pp'])
        for tag, title in [('blackout', '遮挡'), ('first6', '恢复 1–6'), ('last10', '恢复 7–16')]:
            a, b = groups[tag]['base'], groups[tag]['full']
            change = min((b['half']-a['half'])/max(1, a['target_lanes']),
                         b['successor_recall']-a['successor_recall'])
            check(name+' · '+title+' 召回变化下限（百分点）', change*100, -gate['recovery_tolerance_pp'])
    return dict(passed=all(c['ok'] for c in checks), checks=checks)


def verify_reentry(base, full, identifiers):
    # IDs in each run grow monotonically, including across the five empty history frames.
    # After that gap the numbers may differ. Check identity continuity by a fixed bijection.
    assert base.keys() == full.keys()
    assert all(base[k] == full[k] for k in base if k != 'ids')
    forward, reverse = identifiers
    assert len(base['ids']) == len(full['ids']) == len(base['p'])
    for previous, current in zip(base['ids'], full['ids']):
        assert forward.setdefault(previous, current) == current
        assert reverse.setdefault(current, previous) == previous


def web():
    held, fresh, old = (read(OUT/(name+'.json')) for name in ('held', 'fresh', 'original'))
    decision = read(OUT/'selection.json')
    assert decision['gate'] == read(OUT/'audit.json')['gate']
    assert decision['checkpoint'] == digest(OUT/'best.pt')
    ci = read(OUT/'uncertainty.json')['result']
    result = qualify(held, fresh, old, ci, decision['gate'])
    print('passed', result['passed'], [c for c in result['checks'] if not c['ok']])
    for item in (held, fresh, old):
        assert item['selection'] == digest(OUT/'selection.json')
        fields = ('tp', 'half', 'true_edges', 'pred', 'repeated', 'frames')
        totals = {name: {k: np.zeros(len(fields), 'i8') for k in ARMS} for name in item['groups']}
        for clip in item['clips']:
            rows = read(WEB/(clip['name']+'.json'))
            assert len(rows) == clip['length']
            events = {k: [] for k in ARMS if k != 'base'}
            reentry = {}
            for j, row in enumerate(rows):
                assert (WEB/row['image']).stat().st_size > 0
                for mode, frame in [('auto', row), *row['blocked'].items()]:
                    phase = None if mode == 'auto' else j-int(mode)
                    assert phase is None or 0 <= phase < 36
                    if phase is not None and phase >= 20 and not any(decision['recovery']):
                        verify_reentry(frame['base'], frame['full'], reentry.setdefault(mode, ({}, {})))
                    for name in phases(phase):
                        for k in ARMS:
                            totals[name][k] += [*frame[k]['counts'], 1]
                    a = np.asarray(frame['base']['counts'])
                    for k, changes in events.items():
                        b = np.asarray(frame[k]['counts'])
                        assert len(frame[k]['p']) == b[3]
                        if (a != b).any():
                            changes.append([j, mode, *(b-a).tolist()])
            clip['events'] = events
        for name, group in item['groups'].items():
            for k in ARMS:
                assert totals[name][k].tolist() == [group[k][field] for field in fields]
    info = dict(held=held, old=old, fresh=fresh, ci=ci, result=result,
                plan={k:decision[k] for k in ('epoch', 'auto', 'recovery')})
    atomic_json(OUT/'qualification.json', result)
    tmp = WEB/'review.tmp'
    shutil.copyfile(Path(__file__).with_name('metis_v4.html'), tmp)
    dump_clip('metrics', info)
    tmp.replace(WEB/'index.html')
    print('verified', [len(x['clips']) for x in (held, fresh, old)])
