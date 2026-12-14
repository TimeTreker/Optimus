"""Export self-contained camera/geometry clips for the CPU replay server."""
import base64,gzip,json,hashlib,multiprocessing as mp
from pathlib import Path
import numpy as np
from align5k import OUT,ROOT,read,digest,atomic_json
from export_sd5k import VIEW,write,compact
from export_scene_samples import image_uri
import build_memory5k as b

def export(c):
    with gzip.open(OUT/f'stable-{c:02d}.gz','rt') as f:frames=json.load(f)
    assert len(frames)==100
    delta=[];tp=[];has=[];missing=[]
    for j,rec in enumerate(frames):
        r=b.data.rows[100*c+j]
        photo=(Path(r['folder'])/r['files']['front']).read_bytes()
        assert photo.startswith(b'\xff\xd8') and photo.endswith(b'\xff\xd9')
        rec.update(photo=image_uri(photo,'jpeg'),frame=r['frame'])
        hits=[]
        for key in ['prev','now']:
            g=rec[key]
            actual=[l['ref'] for l in g['lanes'] if l['ref']>=0]
            assert len(set(actual))==len(actual)
            assert all(0<=i<len(rec['ref']) for i in actual)
            hits.append(len(actual))
            if rec['blocked']:
                assert all(l['age']>0 for l in g['lanes'])
        if j in (39,69):
            tp.append(hits)
            delta.append(hits[1]-hits[0])
            has.append(len(rec['now']['fragments']))
            missing.append(len(rec['ref'])-hits[1])
    body=base64.b64encode(gzip.compress(compact(frames).encode(),compresslevel=3,mtime=0)).decode()
    name=f'map-{c:02d}.js'
    write(VIEW/name,'window.vectorClip('+str(c)+',"'+body+'");')
    assert len(json.loads(gzip.decompress(base64.b64decode(body))))==100
    return dict(route=r['route'],weather=r['weather'],index=c,file=name,hits=tp,delta=delta,parts=has,miss=missing)
def main():
    report=read(OUT/'stable.json')
    assert report['manifest']==digest(ROOT/'samples.json')
    key=hashlib.sha256((digest(Path(__file__))+digest(OUT/'stable.json')+''.join(
        digest(OUT/f'stable-{i:02d}.gz') for i in range(50))).encode()).hexdigest()
    cache=OUT/'export.json'
    if cache.exists() and read(cache)['key']==key and all((VIEW/f'map-{i:02d}.js').exists() for i in range(50)):
        clips=read(cache)['clips']
    else:
        with mp.get_context('fork').Pool(8,initializer=b.start_worker) as pool:clips=pool.map(export,range(50))
        atomic_json(cache,dict(key=key,clips=clips))
    for i,start in enumerate([30,60]):
        counts=np.sum([e['hits'][i] for e in clips],axis=0)
        assert list(counts)==[report['metrics'][str(start)]['9'][arm]['tp'] for arm in report['arms']]
        print(start,'better/same/worse',*[sum(np.sign(e['delta'][i])==k for e in clips) for k in [1,0,-1]])
    automatic=read(OUT/'automatic.json') if (OUT/'automatic.json').exists() else None
    if automatic:assert automatic['manifest']==report['manifest']
    data=dict(report=report,clips=clips,probe=read(OUT/'probe.json'),key=key[:10],automatic=automatic)
    html=Path('geo3.html').read_text()
    write(VIEW/'index.html',html.replace('/*DATA*/null',compact(data).replace('</','<\\/')))
    print('validated 5000 frames')
if __name__=='__main__':main()
