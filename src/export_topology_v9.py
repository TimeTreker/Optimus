"""Export synchronized front-camera and paired topology playback. No inference in the browser."""
import base64
from collections import Counter,defaultdict
import gzip
import json
import multiprocessing as mp
from pathlib import Path

from audit_topology_v5 import compact,write,VIEW
from audit_topology_v9 import group_names,ARMS as BASE_ARMS
from topology_v5_data import OUT,ROOT,MANIFEST,read,digest,atomic_json


DEST = OUT/'timing'
ARMS = BASE_ARMS+('early',)


def export_one(c):
    samples = read(ROOT/'samples.json')[100*c:100*c+100]
    with gzip.open(DEST/f'replay-{c:02d}.gz','rt') as f:
        frames = json.load(f)
    assert len(frames)==100
    events = []
    sums = defaultdict(Counter)
    changes = []
    prior = {(r['index']%100,str(r['start'])):r for r in read(OUT/'diagnosis.json')['frames'] if r['index']//100==c}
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
            left = 'shape'
            if d>=20:
                for item in prior[j,mode]['changes']:
                    result = {k:item[k] for k in ('ref','lost','id','distance','reason','age','support')}
                    for arm in ('early','precise','fixed','timed','rigid'):
                        lanes = data.get(arm,data['guarded'])['lanes']
                        result[arm] = any(l['halfRef']==item['ref'] for l in lanes)
                    changes.append(dict(**result,at=j,mode=mode,phase=d-19,frame=row['frame'],clip=c))
            a = data.get(left,data['guarded'])
            for name in ('early',):
                b = data.get(name,data['guarded'])
                delta = [b[k]-a[k] for k in ('tp','half','hits')]
                if any(delta) or d==9 or (mode=='sensor' and j==50):
                    events.append(dict(at=j,mode=mode,phase=d-19,frame=row['frame'],clip=c,
                                       left=left,right=name,delta=delta,
                                       before=[a[k] for k in ('tp','half','hits')]))
    body = base64.b64encode(gzip.compress(compact(frames).encode(),compresslevel=2,mtime=0)).decode()
    assert len(json.loads(gzip.decompress(base64.b64decode(body))))==100
    name = f'map-{c:02d}.js'
    write(VIEW/name,'window.vectorClip('+str(c)+',"'+body+'");')
    return dict(route=sample['route'],weather=sample['weather'],index=c,file=name),sums,events,changes


def main():
    metrics = read(DEST/'metrics.json')
    train = read(OUT/'training.json')
    assert metrics['manifest']==digest(ROOT/'samples.json')==MANIFEST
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
    assert len(changes)==98 and sum(v['lost'] for v in changes)==66
    raw = dict(key=key,clips=clips,events=events,changes=changes)
    atomic_json(OUT/'export.json',raw)
    diag = read(OUT/'diagnosis.json')
    payload = dict(**raw,metrics=metrics,training=train,phases=diag['phases'],paired=read(DEST/'paired.json'))
    html = Path('topology_v9.html').read_text()
    assert html.count('/*DATA*/null')==1
    write(VIEW/'index.html',html.replace('/*DATA*/null',compact(payload).replace('</','<\\/')))
    print('PASS 5000 original camera frames, all',len(sums),'group and model combinations')


if __name__=='__main__':
    main()
