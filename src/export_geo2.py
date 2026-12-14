"""Read-only replay of the geometric service and topology visibility experiment."""
import json,gzip,base64,time,multiprocessing as mp
from pathlib import Path
import numpy as np
from align5k import OUT,ROOT,read,atomic_json,digest
from export_sd5k import compact,write,VIEW
from export_scene_samples import image_uri
import build_memory5k as b

def run(c):
    with gzip.open(OUT/f'geo-{c:02d}.gz','rt') as f:frames=json.load(f)
    with gzip.open(OUT/f'hint-{c:02d}.gz','rt') as f:hints=json.load(f)
    assert len(frames)==len(hints)==100
    examples=[]
    for j,h in enumerate(hints):
        frames[j]['hint']=h
        if h['cases']:
            stale=h['cases']['stale'];guard=h['cases']['guard']
            assert len(guard['bad'])==len(guard['sd'])==len(guard['w'])
            if any(stale['bad']):examples.append([j,int(any(guard['bad'])),len(h['corr'])])
        if j>=45 and j<82:assert not h['lane']['lanes']
    for j,rec in enumerate(frames):
        i=c*100+j
        r=b.data.rows[i]
        raw=(Path(r['folder'])/r['files']['front']).read_bytes()
        assert raw.startswith(b'\xff\xd8')
        rec['photo']=image_uri(raw,'jpeg')
        rec['frame']=r['frame']
        _,t=b.data.references(i)
        rec['ref']=np.rint(t['center'].numpy()*100).astype(int).tolist()
        for name in ('short','long','topology'):
            ids={l['id'] for l in rec[name]['lanes']}
            assert all(x in ids and y in ids for x,y in rec[name]['links'])
        for m in rec['maps'].values():
            m['estimate']['shift']=[round(q,4) for q in m['estimate']['shift']]
            for key in ('spread','trust'):m['estimate'][key]=round(m['estimate'][key],3)
            m['error']=round(m['error'],4)
            m['bias']=[round(q,4) for q in m['bias']]
    encoded=base64.b64encode(gzip.compress(compact(frames).encode(),compresslevel=2,mtime=0)).decode()
    name=f'location-{c:02d}.js'
    write(VIEW/name,'window.geoClip('+str(c)+',"'+encoded+'");')
    assert len(json.loads(gzip.decompress(base64.b64decode(encoded))))==100
    return dict(index=c,route=r['route'],weather=r['weather'],file=name,examples=examples)

def main():
    report=read(OUT/'location.json');bench=read(OUT/'benchmark.json')
    assert digest(ROOT/'samples.json')==report['manifest']
    coast=read(OUT/'blackout.json')
    assert coast['manifest']==report['manifest']
    signature=digest(OUT/'location.json')+digest(OUT/'blackout.json')+digest(Path(__file__))
    manifest=OUT/'geo_replay.json'
    if manifest.exists() and read(manifest)['key']==signature and all((VIEW/f'location-{i:02d}.js').is_file() for i in range(50)):
        clips=read(manifest)['clips']
    else:
        with mp.get_context('fork').Pool(8,initializer=b.start_worker) as pool:
            clips=pool.map(run,range(50))
        atomic_json(manifest,dict(key=signature,clips=clips))
    data=dict(report=report,bench=bench,clips=clips,coast=coast)
    html=Path('geo2.html').read_text()
    write(VIEW/'index.html',html.replace('/*DATA*/null',compact(data).replace('</','<\\/')))
    print('validated',len(clips)*100,'frames')
if __name__=='__main__':main()
