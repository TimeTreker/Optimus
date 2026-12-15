"""Export synchronized front-camera and paired topology playback. No inference in the browser."""
import base64
from collections import Counter,defaultdict
import gzip
import json
import multiprocessing as mp
from pathlib import Path

from audit_topology_v5 import compact,write,VIEW
from audit_topology_v10 import group_names,ARMS as FIRST,MORE,COMBINED
from topology_v5_data import OUT,ROOT,MANIFEST,read,digest,atomic_json


DEST = OUT/'combined'
ARMS = FIRST+tuple(MORE)+tuple(COMBINED)


def export_one(c):
    samples = read(ROOT/'samples.json')[100*c:100*c+100]
    with gzip.open(DEST/f'replay-{c:02d}.gz','rt') as f:
        frames = json.load(f)
    assert len(frames)==100
    events = []
    sums = defaultdict(Counter)
    changes = []
    prior = {(r['at'],r['mode']):r for r in traces if r['clip']==c}
    for j,(row,sample) in enumerate(zip(frames,samples,strict=True)):
        photo = (Path(sample['folder'])/sample['files']['front']).read_bytes()
        assert photo.startswith(b'\xff\xd8') and photo.endswith(b'\xff\xd9')
        row.update(photo='data:image/jpeg;base64,'+base64.b64encode(photo).decode(),frame=sample['frame'])
        for mode in ('sensor','visible','30','60'):
            if mode not in row:
                continue
            data = row[mode]
            d = j-int(mode) if mode.isdigit() else -1
            groups = group_names(mode,d) if d>=0 else (['automatic'] if mode=='sensor' else [])
            for name in ARMS:
                g = data.get(name,data['guarded'])
                ids = {v['id']:v['ref'] for v in g['lanes']}
                refs = [v for v in ids.values() if v>=0]
                assert len(set(refs))==len(refs) and all(k<len(row['ref']) for k in refs)
                assert sum([ids[a],ids[b]] in row['links'] for a,b in g['links'])==g['hits']
                g['tp'] = len(refs)
                for group in groups:
                    sums[group,name].update(tp=g['tp'],pred=len(ids),half=g['half'],true_edges=g['hits'])
            if not groups:
                continue
            left = 'early'
            if d>=20:
                details = prior[j,mode]
                def record(item,kind):
                    status,distances = {},{}
                    for name in ARMS:
                        graph = data.get(name,data['guarded'])
                        lanes = graph['lanes']
                        if kind=='lane':
                            status[name] = any(l['halfRef']==item['ref'] for l in lanes)
                            q = next(l for l in lanes if l['id']==item['id'])
                            distances[name] = q.get('distance') if q['ref']==item['ref'] else None
                        else:
                            mapping = {l['id']:l['ref'] for l in lanes}
                            status[name] = any([mapping[u],mapping[v]]==item['ref'] for u,v in graph['links'])
                    assert status['early']==item['hits']['early'] and status['shape']==item['hits']['shape']
                    changes.append(dict(**item,kind=kind,results=status,matched_distance=distances,
                                        at=j,mode=mode,phase=d-19,frame=row['frame'],clip=c))
                for item in details['lanes']:
                    record(item,'lane')
                for item in details['links']:
                    record(item,'link')
            a = data.get(left,data['guarded'])
            b = data.get(primary,data['guarded'])
            delta = [b[k]-a[k] for k in ('tp','half','hits')]
            if any(delta) or d==9 or (mode=='sensor' and j==50):
                events.append(dict(at=j,mode=mode,phase=d-19,frame=row['frame'],clip=c,
                                   left=left,right=primary,delta=delta,before=[a[k] for k in ('tp','half','hits')]))
    body = base64.b64encode(gzip.compress(compact(frames).encode(),compresslevel=2,mtime=0)).decode()
    assert len(json.loads(gzip.decompress(base64.b64decode(body))))==100
    name = f'map-{c:02d}.js'
    write(VIEW/name,'window.vectorClip('+str(c)+',"'+body+'");')
    return dict(route=sample['route'],weather=sample['weather'],index=c,file=name),sums,events,changes


def main():
    global traces,primary
    metrics = read(DEST/'metrics.json')
    paired = read(DEST/'paired.json')
    primary = paired['checked']
    traces = read(OUT/'diagnosis.json')['frames']
    train = read(OUT/'training.json')
    assert metrics['manifest']==digest(ROOT/'samples.json')==MANIFEST
    train['methods']['cal'] = read(OUT/'calibration/training.json')['methods']['point']
    assert train['methods']==metrics['models']
    key = digest(DEST/'metrics.json')[:12]
    clips,sums,events,changes = [],defaultdict(Counter),[],[]
    with mp.get_context('fork').Pool(8) as pool:
        for clip,stats,items,trace in pool.imap(export_one,range(50)):
            clips.append(clip)
            events.extend(items)
            changes.extend(trace)
            for k,cnt in stats.items():
                sums[k].update(cnt)
    assert len(sums)==len(metrics['groups'])*len(ARMS)
    for (group,name),cnt in sums.items():
        expected = metrics['groups'][group][name]
        assert all(cnt[k]==expected[k] for k in ('tp','pred','half','true_edges'))
    assert len(changes)==30 and sum(v['kind']=='lane' for v in changes)==22
    for arm in ARMS:
        print(arm,'recovered / restored / retained',
              sum(v['kind']=='lane' and v['results'][arm] for v in changes),
              sum(v['kind']=='link' and v['lost'] and v['results'][arm] for v in changes),
              sum(v['kind']=='link' and not v['lost'] and v['results'][arm] for v in changes))
    raw = dict(primary=primary,key=key,clips=clips,events=events,changes=changes)
    atomic_json(OUT/'export.json',raw)
    payload = dict(**raw,metrics=metrics,training=train,paired=paired)
    html = Path('topology_v10.html').read_text()
    assert html.count('/*DATA*/null')==1
    write(VIEW/'index.html',html.replace('/*DATA*/null',compact(payload).replace('</','<\\/')))
    print('PASS 5000 original camera frames, all',len(sums),'group and model combinations')


if __name__=='__main__':
    main()
