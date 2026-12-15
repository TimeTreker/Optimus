"""Export synchronized front-camera and paired topology playback. No inference in the browser."""
import base64
from collections import Counter,defaultdict
import gzip
import json
import multiprocessing as mp
from pathlib import Path

from audit_topology_v5 import compact,write,VIEW
from audit_topology_v8 import group_names,ARMS
from topology_v5_data import OUT,ROOT,MANIFEST,read,digest,atomic_json


def export_one(c):
    samples = read(ROOT/'samples.json')[100*c:100*c+100]
    with gzip.open(OUT/f'replay-{c:02d}.gz','rt') as f:
        frames = json.load(f)
    assert len(frames)==100
    events = []
    sums = defaultdict(Counter)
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
            left = 'shape' if d>=20 else 'supervised'
            a = data.get(left,data['guarded'])
            for name in (('paired','adaptive','continued','gate7') if d>=20 else ('adaptive',)):
                b = data.get(name,data['guarded'])
                delta = [b[k]-a[k] for k in ('tp','half','hits')]
                if any(delta):
                    events.append(dict(at=j,mode=mode,phase=d-19,frame=row['frame'],clip=c,
                                       left=left,right=name,delta=delta,
                                       before=[a[k] for k in ('tp','half','hits')]))
    body = base64.b64encode(gzip.compress(compact(frames).encode(),compresslevel=2,mtime=0)).decode()
    assert len(json.loads(gzip.decompress(base64.b64decode(body))))==100
    name = f'map-{c:02d}.js'
    write(VIEW/name,'window.vectorClip('+str(c)+',"'+body+'");')
    return dict(route=sample['route'],weather=sample['weather'],index=c,file=name),sums,events


def main():
    metrics = read(OUT/'metrics.json')
    train = read(OUT/'training.json')
    assert metrics['manifest']==digest(ROOT/'samples.json')==MANIFEST
    assert train['methods']==metrics['models']
    key = digest(OUT/'metrics.json')[:12]
    clips,sums,events = [],defaultdict(Counter),[]
    with mp.get_context('fork').Pool(8) as pool:
        for clip,stats,items in pool.imap(export_one,range(50)):
            clips.append(clip)
            events.extend(items)
            for k,cnt in stats.items():
                sums[k].update(cnt)
    assert len(sums)==len(metrics['groups'])*len(ARMS)
    for (group,name),cnt in sums.items():
        expected = metrics['groups'][group][name]
        assert all(cnt[k]==expected[k] for k in ('tp','pred','half','true_edges'))
    raw = dict(key=key,clips=clips,events=events)
    atomic_json(OUT/'export.json',raw)
    diag = read(OUT/'diagnosis.json')
    payload = dict(**raw,metrics=metrics,training=train,arch=diag['arch'],paired=read(OUT/'paired.json'))
    html = Path('topology_v8.html').read_text()
    assert html.count('/*DATA*/null')==1
    write(VIEW/'index.html',html.replace('/*DATA*/null',compact(payload).replace('</','<\\/')))
    print('PASS 5000 original camera frames, all',len(sums),'group and model combinations')


if __name__=='__main__':
    main()
