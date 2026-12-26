"""Read immutable V1.31 checkpoints using the original evaluation clock.
This process runs beside training, with its own read-only model and CUDA cap.
"""
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import fcntl
import time, sys
import torch
import cv2
from evaluate_acs_v131 import (WEB, ROOT, read, save, Stream, attach_packet, combine,
    decode, counts, amp, current_scan, setup, digest, DEST)
from measure_acs_v131 import path_for

WORK = ROOT / 'drive-trend'
INDEX = WEB / 'drive-trend.json'
ARCHIVE = DEST / 'g4'
YIELD = ROOT / 'yield-request'
FIELDS = 'n inside in_bad in_hit in_fp raised raised_hit raised_bad low low_hit low_bad occ hit bad fp abstain known f_hit f_union road_tp road_gt road_union edge_hit edge_gt edge_valid edge_pred long samples'.split()
TARGETS = 'n inside raised low occ known road_gt edge_gt samples'.split()


def interrupt():
    if YIELD.exists():
        raise SystemExit(75)


def start():
    interrupt()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    assert torch.cuda.mem_get_info()[0] > 12 * 2**30
    torch.cuda.set_per_process_memory_fraction(.23)
    torch.manual_seed(1131701)


def data():
    m = read(ROOT / 'manifest.json')
    dev = {e['tag']:e for e in m['dev']}
    original = read(ARCHIVE / 'g4.json')
    assert len(dev) == len(original['clips']) == 43 and m['locked'] == 6
    assert {e['tag'] for e in original['clips']} == set(dev)
    return dev, original, read(ROOT / 'extended/plan.json')


def net_for(i,plan):
    path = path_for(i)
    ref = torch.load(path, mmap=True, map_location='cpu', weights_only=True)
    assert ref['progress']['trained'] == sum(g['frames'] for g in plan['groups'][:i])
    assert ref['manifest'] == plan['manifest'] and ref['group'] == i
    return setup('cuda', path).eval()


def keep(c):
    return {k: c.get(k, 0) for k in FIELDS}


@torch.no_grad()
def replay(model, e, limit=None):
    clip = Stream(e, 0, hold=-1, drop=False, supervise=False)
    state = None
    end = min(limit or e['n'], e['n'])
    out = []
    def load(a):
        raw = clip.window(a, min(end, a+10), False)[0]
        attach_packet(e, raw)
        return raw
    def inputs():
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(load, 0)
            for a in range(0, end, 10):
                interrupt()
                raw = pending.result()
                if a+10 < end:
                    pending = pool.submit(load, a+10)
                yield a,raw
    for a,raw in inputs():
        with amp('cuda'):
            y = model(raw, state)
        state = y['state']
        assert torch.isfinite(y['chart']).all()
        chart, label = (y['chart'] >= 0).cpu().numpy(), y['label'].cpu().numpy()
        del y
        for j,f in enumerate(raw[0]):
            assert a+j == f.index
            record = read(ARCHIVE / e['tag'] / f'{f.index}.json')
            assert record['frame'] == f.frame and record['index'] == f.index
            assert record['fresh'] == (current_scan(f) is not None)
            if not record['valid']:
                continue
            pred = combine(label[j], chart[j])
            c = keep(counts(decode(record['fixed']), pred, record['cells']))
            assert all(c[k] == record['scores']['joint'].get(k,0) for k in TARGETS)
            out.append(dict(i=f.index,frame=f.frame,fresh=record['fresh'],c=c))
    return out


def smoke():
    start()
    dev, original, plan = data()
    net = net_for(4,plan)
    t = time.monotonic()
    for tag in ('dev-26','dev-772'):
        rows = replay(net,dev[tag],30)
        old = read(ARCHIVE / tag / 'frames.json')
        diff = Counter()
        for row in rows:
            c = keep(old[row['i']]['scores']['joint'])
            diff.update({k:abs(c[k]-row['c'][k]) for k in FIELDS})
        print('MATCH',tag,len(rows),{k:v for k,v in diff.items() if v},flush=True)
        assert not any(diff.values())
    assert not any(p.grad is not None for p in net.parameters())
    print('PASS', round(60/(time.monotonic()-t),2), 'frames/s',torch.cuda.max_memory_reserved()//2**20,'MiB')


def total(rows):
    c = Counter()
    for r in rows:
        c.update(r)
    return dict(c)


def summary(clips, results, spec):
    # The positive clips are selected exclusively by the locked reference.
    # Require equality of every reference denominator, not just the clip count.
    def collect(selected):
        return total(row['c'] for tag in selected for row in results[tag])
    quick = [e['tag'] for e in clips if e['split']=='quick']
    paths = sorted({e['path'] for e in clips})
    fixed = collect(quick)
    assert fixed['n']==900 and fixed['raised']==0 and fixed['inside']==131
    positives = [dict(row,path=e['path']) for e in clips if e['tag'] in results
                 for row in results[e['tag']] if row['c']['inside']]
    def subset(test):
        return total(r['c'] for r in positives if test(r))
    def road(test):
        s = subset(test)
        return {k:v for k,v in s.items() if k in ('n','inside','in_bad','in_hit',
                                                  'raised','raised_bad','raised_hit','low','low_bad','low_hit')}
    allroad = road(lambda r: True)
    assert (allroad['inside'],allroad['raised'],allroad['low'])==(869,499,23)
    result = dict(**spec, quick=fixed, road=allroad, late=road(lambda r: not r['fresh']),
                  fresh=road(lambda r:r['fresh']),
                  by_path={p:road(lambda r:r['path']==p) for p in paths if any(r['path']==p for r in positives)})
    if len(results)==43 and all(len(results[e['tag']])==e['n']-1 for e in clips):
        result['full'] = collect(results)
        result['new'] = collect(e['tag'] for e in clips if e['split']=='new')
        result['paths'] = {p:collect(e['tag'] for e in clips if e['path']==p) for p in paths}
        assert result['full']['n']==9555 and result['new']['n']==7078
        assert len(paths)==22
    return result


def run(last, full):
    start()
    dev, original, plan = data()
    clips = original['clips']
    assert sum(e['n'] for e in clips)==9598
    assert 5 <= last <= 45 and all(5<=i<=last for i in full)
    assert path_for(last).exists()
    WORK.mkdir(exist_ok=True)
    lock = (WORK/'trend.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    snapshot = {e['tag']:read(ARCHIVE / e['tag'] / 'frames.json') for e in clips}
    # For non-panel clips only the prefix through the final positive is
    # needed. Finish that 10-frame window to preserve the original batch.
    ends = {}
    for e in clips:
        tag = e['tag']
        rows = snapshot[tag]
        assert len(rows)==dev[tag]['n']==e['n'] and sum(r['valid'] for r in rows)==e['n']-1
        assert all(r['index']==j and r['tag']==tag for j,r in enumerate(rows))
        indices = [r['index'] for r in rows if r['valid'] and r['scores']['joint']['inside']]
        if e['split']=='quick':
            ends[tag] = e['n']
        elif indices:
            ends[tag] = min(e['n'],10*(indices[-1]//10+1))
    assert len(ends)==10
    proto = dict(script=digest(Path(__file__).read_bytes()),manifest=plan['manifest'],
                 reference=digest((ARCHIVE/'g4.json').read_bytes()))
    report = read(INDEX) if INDEX.exists() else dict(protocol=proto,rows={})
    assert report['protocol']==proto
    t = time.monotonic()
    frames = 0
    def tick(phase,i,tag=None):
        report['state'] = dict(phase=phase,group=i,tag=tag,last=last,full=full,updated=time.time(),
                               speed=round(frames/max(time.monotonic()-t,.01),2),frames=frames)
        save(INDEX,report)
    def one(i, complete=False):
        nonlocal frames
        interrupt()
        spec = dict(group=i,trained=sum(g['frames'] for g in plan['groups'][:i]),
                    checkpoint=digest(path_for(i).read_bytes()))
        key = str(i)
        if key in report['rows']:
            old = report['rows'][key]
            assert all(old[k]==v for k,v in spec.items())
            if not complete or 'full' in old:
                return
        folder=WORK/f'g{i:03d}'
        folder.mkdir(exist_ok=True)
        model, result = None, {}
        for e in clips:
            tag = e['tag']
            limit = e['n'] if complete else ends.get(tag)
            if not limit:
                continue
            interrupt()
            tick('full' if complete else 'panel',i,tag)
            path=folder/(tag+'.json')
            cache=read(path) if path.exists() else None
            if cache:
                assert cache['spec']==spec and cache['protocol']==proto
                if cache['limit']>=limit:
                    result[tag]=cache['rows']
                    continue
            archived=ARCHIVE if i==4 else DEST/f'e{i}'
            if i==4 or (e['split']=='quick' and (archived/'quick-done.json').exists()):
                assert read(archived / tag / 'trained.json')['trained']==spec['trained']
                sample=read(archived / tag / 'frames.json')
                assert len(sample)==e['n']
                for a,b in zip(sample,snapshot[tag],strict=True):
                    assert all(a[k]==b[k] for k in ('index','frame','fresh','valid','tag','path'))
                    assert all(a['scores']['joint'].get(k,0)==b['scores']['joint'].get(k,0) for k in TARGETS)
                rows=[dict(i=r['index'],frame=r['frame'],fresh=r['fresh'],c=keep(r['scores']['joint']))
                      for r in sample if r['valid']]
                limit=e['n']
            else:
                if model is None:
                    model=net_for(i,plan)
                rows=replay(model,dev[tag],limit)
                frames+=limit
            assert len(rows)==sum(r['valid'] for r in snapshot[tag][:limit])
            if cache:
                assert rows[:len(cache['rows'])]==cache['rows']
            save(path,dict(spec=spec,protocol=proto,limit=limit,rows=rows))
            result[tag]=rows
        row=summary(clips,result,spec)
        if complete:
            for k in TARGETS:
                assert row['full'][k]==original['groups']['all']['joint'][k]
        if i==4:
            assert row['full']==keep(original['groups']['all']['joint'])
        if key in report['rows']:
            assert all(row[k]==v for k,v in report['rows'][key].items())
        report['rows'][key]=row
        tick('checked',i)
        print('CHECKED',i,complete,row['road'],report['state']['speed'],'fps',
              torch.cuda.max_memory_reserved()//2**20,'MiB',flush=True)
    tick('start',4)
    one(4,True)
    for i in dict.fromkeys([5,last,*range(10,last+1,5),*range(last-1,5,-1)]):
        one(i)
    for i in full:
        one(i,True)
    tick('done',last)


if __name__ == '__main__':
    if sys.argv[1]=='smoke':
        smoke()
    else:
        assert sys.argv[1]=='run'
        run(int(sys.argv[2]), list(map(int,sys.argv[3:])))
