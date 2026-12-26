from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib
import numpy as np
m=json.loads(Path('/job/manifest.json').read_bytes())
plan=json.loads(Path('/job/extended/plan.json').read_bytes())
tags={tag for g in plan['groups'] for tag in g['tags']}
r=defaultdict(Counter)
for e in m['train']+m['dev']:
    subset='train' if e['tag'] in tags else 'dev' if e['name']=='dev' else 'excluded'
    c=r[subset]
    root=Path(e['folder'])
    raw=(root/'samples.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==e['sha']
    rows=list(map(json.loads,raw.splitlines()))
    assert len(rows)==e['n']
    c['clips']+=1
    c['frames']+=len(rows)
    c['files '+','.join(sorted(p.name for p in root.iterdir()))]+=1
    c['manifest '+','.join(sorted(json.loads((root/'manifest.json').read_bytes())))]+=1
    for row in rows:
        c['schema '+','.join(sorted(row))]+=1
        c['sensors '+','.join(sorted(row['files']))]+=1
        c['vehicle '+','.join(sorted(row['vehicle']))]+=1
        c['same_capture']+=int(len({row['capture_times_s'][k] for k in ('front','rear','left','right','lidar')})==1)
    cloud=np.load(root/rows[0]['files']['lidar'],mmap_mode='r',allow_pickle=False)
    c['scan0 '+str(cloud.dtype)+' '+str(cloud.shape[1:])]+=1
assert r['train']['frames']==440756
out=Path('/trial/web/sensor-schema.json')
out.write_text(json.dumps(r,indent=2))
print(r['train'],{k:(v['frames'],v['same_capture']) for k,v in r.items()})
schema=Counter()
phases=Counter()
clips=0
for e in m['train']:
    if e['tag'] not in tags or e['name']!='expert': continue
    root=Path(e['folder'])
    labels=root/'labels.jsonl'
    rows=list(map(json.loads,labels.read_bytes().splitlines()))
    assert len(rows)==e['n']
    for r in rows:
        schema[','.join(sorted(r))]+=1
        phases[r.get('scene_phase')]+=1
    clips+=1
assert clips==349 and sum(schema.values())==120377
print(clips,schema,phases.most_common(20))
Path('/trial/web/expert-schema.json').write_text(json.dumps(dict(clips=clips,schema=schema,phases=phases),indent=2))
