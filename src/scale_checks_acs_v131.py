"""Evaluate fixed checkpoints off the training path, using the original CPU protocol."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import sys
import time
import cv2
import torch
import intermediate_acs_v131 as cpu
from measure_acs_v131 import OUT, WEB, ROOT, PRIOR, panels, path_for, save, read, digest, setup

# The original worker already handles groups 4/10/20/30/40/45.
GROUPS = (4, 5, 6, 7, 8, 9, 15, 25, 35)
PUBLIC = WEB / 'scale-checks.json'
CACHE = ROOT / 'scale-checks'
VERIFY = ('frames', 'valid', 'windows', 'occupied')


def protocol():
    fixed = read(OUT)
    assert fixed['version'] == digest(Path('measure_acs_v131.py').read_bytes())
    sets = panels()
    assert fixed['panels'] == {k: [dict(tag=e['tag'], n=e['n']) for e in es] for k, es in sets.items()}
    m = read(ROOT / 'manifest.json')
    dev = {e['tag']: e for e in m['dev']}
    clips = read(PRIOR / 'g4.json')['clips']
    assert len(clips) == len(dev) == 43 and {e['tag'] for e in clips} == set(dev)
    assert all(dev[e['tag']]['n'] == e['n'] and str(dev[e['tag']]['path']) == str(e['path']) for e in clips)
    assert {e['tag'] for e in sets['dev']} == {e['tag'] for e in clips if e['split'] == 'quick'}
    plan = read(ROOT / 'extended/plan.json')
    assert plan['isolated'] == 6 and plan['dev'] == 9598
    held = set(plan['reserved'])
    train = [t for g in plan['groups'] for t in g['tags']]
    assert len(train) == len(set(train)) == 1798 and not set(train).intersection(held | set(dev))
    assert sum(e['n'] for e in clips) == 9598
    return fixed, sets, plan, clips, dev


def summarize(rows, entries):
    batch = [rows[e['tag']] for e in entries]
    assert all(r['frames'] == e['n'] and r['tag'] == e['tag'] for r, e in zip(batch, entries, strict=True))
    return cpu.pool(batch)


def full_report(rows, clips):
    paths = defaultdict(list)
    splits = defaultdict(list)
    for e in clips:
        paths[str(e['path'])].append(e)
        splits[e['split']].append(e)
    result = summarize(rows, clips)
    assert result['frames'] == 9598 and result['valid'] == 9555
    result['paths'] = {k: summarize(rows, es) for k, es in paths.items()}
    result['splits'] = {k: summarize(rows, es) for k, es in splits.items()}
    return result


def verify_pair(a, b):
    for k in VERIFY:
        assert a[k] == b[k], k
    for field in ('paths', 'splits'):
        if field in a:
            assert a[field].keys() == b[field].keys()
            for key in a[field]:
                verify_pair(a[field][key], b[field][key])


def check():
    fixed, sets, plan, clips, dev = protocol()
    old = read(WEB / 'fixed-group-3.json')
    rows = {e['tag']: read(cpu.DEST / 'g3' / (e['tag']+'.json')) for es in sets.values() for e in es}
    for key, es in sets.items():
        result = summarize(rows, es)
        verify_pair(result, fixed['rows'][0][key])
        assert result['losses'] == old[key]['losses'] and result['metrics'] == old[key]['metrics']
    assert [sum(g['frames'] for g in plan['groups'][:i]) for i in (4, 5)] == [40000, 50000]
    for e in dev.values():
        assert (ROOT / 'labels' / (e['tag']+'.json')).exists()
    print('PASS', len(dev), sum(e['n'] for e in clips), len({e['path'] for e in clips}), flush=True)


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    fixed, sets, plan, clips, dev = protocol()
    sources = {p: digest(Path(p).read_bytes()) for p in (
        'intermediate_acs_v131.py', 'measure_acs_v131.py', 'acs_v113_loss.py', 'acs_v113.py',
        'scale_checks_acs_v131.py', 'evaluate_acs_v131.py')}
    report = dict(version=fixed['version'], sources=sources, full={}, rows={}, milestones=GROUPS)
    if PUBLIC.exists():
        report = read(PUBLIC)
        assert report['sources'] == sources
    def update(phase, group, **kw):
        report['state'] = dict(phase=phase, group=group, updated=time.time(), **kw)
        save(PUBLIC, report)
    try:
        for i in GROUPS:
            key = str(i)
            if (i in (4, 5) and key in report['full']) or (i > 5 and key in report['rows']):
                continue
            snapshot = path_for(i)
            update('waiting', i)
            while not snapshot.exists():
                if any(read(WEB / name)['state'] in ('error', 'stopped', 'blocked')
                       for name in ('device.json', 'extended-device.json')):
                    update('blocked', i)
                    return
                time.sleep(25)
            trained = sum(g['frames'] for g in plan['groups'][:i])
            meta = torch.load(snapshot, map_location='cpu', weights_only=True, mmap=True)
            assert meta['progress']['trained'] == trained and meta['group'] == i
            assert meta['manifest'] == plan['manifest']
            del meta
            stamp = dict(measure=fixed['version'], checkpoint=digest(snapshot.read_bytes()))
            dest = CACHE / f'g{i}'
            dest.mkdir(parents=True, exist_ok=True)
            if (dest / 'spec.json').exists():
                assert read(dest / 'spec.json') == stamp
            else:
                save(dest / 'spec.json', stamp)
            rows = {}
            jobs = ([] if i == 4 else sets['train']) + sets['dev']
            if i in (4, 5):
                jobs += [dev[e['tag']] for e in clips if e['split'] != 'quick']
            quick = {e['tag'] for es in sets.values() for e in es}
            assert len(jobs) == len({e['tag'] for e in jobs})
            def publish():
                if i > 4 and key not in report['rows'] and quick.issubset(rows):
                    row = dict(group=i, trained=trained, source=stamp)
                    for k, es in sets.items():
                        r = summarize(rows, es)
                        verify_pair(r, fixed['rows'][0][k])
                        row[k] = dict(r, clips={e['tag']: cpu.pool([rows[e['tag']]]) for e in es})
                    report['rows'][key] = row
                    print('FIXED', i, row['dev']['losses']['total'], row['dev']['metrics'], flush=True)
                update('measuring', i, frames=sum(r['frames'] for r in rows.values()),
                       total=sum(e['n'] for e in jobs), clips=len(rows), count=len(jobs))
            cpu.NET = setup('cpu', snapshot).eval()
            print('BEGIN', i, trained, len(jobs), flush=True)
            for e in jobs:
                tag = e['tag']
                if (dest / (tag+'.json')).exists():
                    rows[tag] = read(dest / (tag+'.json'))
            publish()
            # Bound allocator growth by renewing workers between blocks. Each
            # clip stays on exactly one worker for its complete causal replay.
            pending = [e for e in jobs if e['tag'] not in rows]
            for offset in range(0, len(pending), 16):
                batch = pending[offset:offset+16]
                with ProcessPoolExecutor(max_workers=min(8, len(batch)), mp_context=get_context('fork')) as pool:
                    tasks = {pool.submit(cpu.replay, e): e['tag'] for e in batch}
                    for task in as_completed(tasks):
                        tag = tasks[task]
                        r = task.result()
                        assert tag == r['tag']
                        save(dest / (tag+'.json'), r)
                        rows[tag] = r
                        publish()
            cpu.NET = None
            if i in (4, 5):
                summary = full_report(rows, clips)
                if i == 5:
                    verify_pair(report['full']['4'], summary)
                report['full'][key] = dict(summary, group=i, trained=trained, source=stamp)
                print('FULL', i, summary['losses']['total'], summary['metrics'], flush=True)
            update('saved', i)
        update('done', GROUPS[-1])
    except Exception as exc:
        update('error', i, message=type(exc).__name__)
        raise


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check()
    else:
        run()
