"""Offline scoring only. Never used by the localization process."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path('/work')


def metrics(x):
    return {k: round(float(v), 7) for k,v in dict(mean=x.mean(), rmse=np.sqrt(np.mean(x*x)),
                p50=np.median(x), p95=np.percentile(x,95), worst=x.max(), half=np.mean(x<=.5)).items()}


def compare(ref, new, group):
    gain = ref-new
    paths, ids = np.unique(group, return_inverse=True)
    n = len(paths)
    sums = np.bincount(ids, weights=gain)
    counts = np.bincount(ids)
    draws = np.random.default_rng(176).integers(0, n, size=(5000,n))
    resampled = sums[draws].sum(1)/counts[draws].sum(1)
    return dict(mean=float(gain.mean()), interval=np.percentile(resampled,[2.5,97.5]).tolist(),
                paths=n, better=int((gain>.01).sum()), worse=int((gain<-.01).sum()),
                worse25=int((gain<-.25).sum()), better25=int((gain>.25).sum()),
                worst=float(gain.min()), best=float(gain.max()))


def score(name):
    root = ROOT/'predictions'/name
    done = json.loads((root/'complete.json').read_bytes())
    manifest = json.loads((ROOT/'manifest.json').read_bytes())
    clips = manifest['clips']
    scenarios = sorted({v[0] for v in done})
    assert len(done) == len(clips)*len(scenarios) and len(scenarios) in (3,4)
    web = ROOT/('web-'+name)
    web.mkdir()
    summary = dict(source=manifest, scenarios={})
    for scenario in scenarios:
        methods = ['gnss','motion','geometry','topology']
        if scenario != 'yaw2':
            methods.insert(1,'legacy')
        results = {}
        cases = []
        paths, refs, samples = [], [], []
        for clip in clips:
            tag = clip['tag']
            rows = json.loads((root/(scenario+'-'+tag+'.json')).read_bytes())
            truth = json.loads((ROOT/'references'/(tag+'.json')).read_bytes())
            assert [r['frame'] for r in rows] == [r[0] for r in truth]
            assert len(rows) == clip['n'] and np.isfinite(truth).all()
            refs.extend(truth)
            samples.extend(rows)
            paths.extend([clip['path']]*len(rows))
            err = {m:np.linalg.norm(np.array([r[m] for r in rows])-np.array(truth)[:,1:3],axis=1)
                   for m in methods}
            gain = err['geometry']-err['topology']
            selected = [int(f(gain)) for f in (np.argmax, np.argmin)]
            cases.append(dict(tag=tag, n=len(rows), mean={k:float(v.mean()) for k,v in err.items()},
                              gain=float(gain.mean()), best=[selected[0],float(gain.max())],
                              worst=[selected[1],float(gain.min())]))
            view = []
            for i,r in enumerate(rows):
                view.append([r['frame'], [round(x,5) for x in truth[i][1:]], r['decision'],
                             *[[round(x,5) for x in r[m]] for m in methods], r['links'], r['eligible'], r.get('support',0),r.get('expanded',False),round(r['yaw'],7)])
            (web/(scenario+'-'+tag+'.json')).write_text(json.dumps(view,separators=(',',':')))
        ref = np.array(refs)
        assert len(samples)==9598 and len(set(paths))==22
        errors = {m:np.linalg.norm(np.array([r[m] for r in samples])-ref[:,1:3], axis=1) for m in methods}
        assert all(np.isfinite(x).all() for x in errors.values())
        results['metrics'] = {k:metrics(x) for k,x in errors.items()}
        results['gain'] = {m:compare(x,errors['topology'],paths) for m,x in errors.items() if m!='topology'}
        results['yaw'] = {m:metrics(np.abs(np.rad2deg(np.angle(
            np.exp(1j*(np.array([r[m] for r in samples])-ref[:,3])))))) for m in ('yaw0','yaw')}
        results['elapsed_ms'] = metrics(np.array([r['ms'] for r in samples]))
        applied = np.array([r['decision']=='topology' for r in samples])
        linked = np.array([r['links']>0 for r in samples])
        assert np.array_equal(errors['geometry'][~applied],errors['topology'][~applied])
        results['cuts'] = {}
        results['expanded'] = sum(r.get('expanded',False) for r in samples)
        for key,mask in [('linked',linked),('applied',applied),('no_links',~linked)]:
            results['cuts'][key] = dict(n=int(mask.sum()),metrics={m:metrics(x[mask]) for m,x in errors.items()})
        results['cases'] = cases
        results['methods'] = methods
        summary['scenarios'][scenario] = results
        print(scenario, 'all', {k:[round(v['mean'],5),round(v['p95'],5)] for k,v in results['metrics'].items()})
        print('topology vs geometry', results['gain']['geometry'])
        print('head-linked frames', int(linked.sum()), 'topology applied', int(applied.sum()), 'yaw MAE',
              [v['mean'] for v in results['yaw'].values()], 'P95 ms', results['elapsed_ms']['p95'])
        print('best and worst clips', [(c['tag'], round(c['gain'],4)) for c in sorted(cases,key=lambda x:x['gain'])[::42]])
    (web/'summary.json').write_text(json.dumps(summary, allow_nan=False, indent=2))


if __name__ == '__main__':
    score(sys.argv[1])
