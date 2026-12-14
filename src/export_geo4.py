"""Export self-contained camera/geometry clips for the CPU replay server."""
import base64,gzip,json,hashlib,multiprocessing as mp
from pathlib import Path
import numpy as np
from align5k import OUT,ROOT,read,digest,atomic_json
from export_sd5k import VIEW,write,compact
from export_scene_samples import image_uri
import build_memory5k as b

def export(c):
    with gzip.open(OUT/f'key-{c:02d}.gz','rt') as f:frames=json.load(f)
    with gzip.open(OUT/f'sensor-{c:02d}.gz','rt') as f:auto=json.load(f)
    with gzip.open(OUT/f'protected-{c:02d}.gz','rt') as f:protected=json.load(f)
    assert len(frames)==len(auto)==len(protected)==100
    recover=[];roll=np.zeros(6,dtype=int)
    totals=np.zeros(4,dtype=int)
    examples=[];delta=[];tp=[];has=[];missing=[]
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
        rec['sensor']=auto[j]
        for k,key in enumerate(['prev','fit','now']):
            g=auto[j][key]
            assert all(l['ref']<len(rec['ref']) for l in g['lanes'])
            totals[k]+=sum(l['ref']>=0 for l in g['lanes'])
        live=auto[j]['now']
        totals[3]+=len(live['chains'])
        if live['chains']:
            count=sum(sum(v is True for v in z['matches']) for z in live['chains'])
            total=sum(len(z['matches']) for z in live['chains'])
            examples.append([j,count,total])
        guard=protected[j]
        rec['sensor']['protected']=guard
        ids={l['id']:l['ref'] for l in guard['lanes']}
        for chain in guard['chains']:
            chain['matches']=[[ids[a],ids[b]] in rec['links'] for a,b in zip(chain['ids'],chain['ids'][1:])]
        def hit_edges(graph):
            indices={l['id']:l['ref'] for l in graph['lanes']}
            return {(indices[a],indices[b]) for a,b in graph['links'] if [indices[a],indices[b]] in rec['links']}
        kept,baseline,filtered=map(hit_edges,[guard,auto[j]['prev'],live])
        if (kept & baseline)-filtered:recover.append([j,len((kept & baseline)-filtered)])
        roll+=[sum(v>=0 for v in ids.values()),len(guard['chains']),len(kept),len(baseline),len(filtered),
               sum(sum(z['matches']) for z in guard['chains'])]
        now=rec['now']
        table={l['id']:l['ref'] for l in now['lanes']}
        for chain in now['chains']:
            ids=chain['ids']
            assert len(ids)==len(set(ids)) and all(v in table for v in ids)
            chain['matches']=[[table[a],table[z]] in rec['links'] for a,z in zip(ids,ids[1:])]
        if j in (39,69):
            tp.append(hits)
            delta.append(hits[1]-hits[0])
            has.append(len(rec['now']['fragments']))
            missing.append(len(rec['ref'])-hits[1])
    body=base64.b64encode(gzip.compress(compact(frames).encode(),compresslevel=3,mtime=0)).decode()
    name=f'map-{c:02d}.js'
    write(VIEW/name,'window.vectorClip('+str(c)+',"'+body+'");')
    assert len(json.loads(gzip.decompress(base64.b64decode(body))))==100
    return dict(route=r['route'],weather=r['weather'],index=c,file=name,totals=totals.tolist(),roll=roll.tolist(),recover=recover,hits=tp,examples=examples,delta=delta,parts=has,miss=missing)
def main():
    report=read(OUT/'results.json')
    assert report['manifest']==digest(ROOT/'samples.json')
    key=hashlib.sha256((digest(Path(__file__))+digest(OUT/'results.json')+''.join(
        digest(OUT/f'key-{i:02d}.gz')+digest(OUT/f'sensor-{i:02d}.gz')+digest(OUT/f'protected-{i:02d}.gz') for i in range(50))).encode()).hexdigest()
    cache=OUT/'export.json'
    if cache.exists() and read(cache)['key']==key and all((VIEW/f'map-{i:02d}.js').exists() for i in range(50)):
        clips=read(cache)['clips']
    else:
        with mp.get_context('fork').Pool(8,initializer=b.start_worker) as pool:clips=pool.map(export,range(50))
        atomic_json(cache,dict(key=key,clips=clips))
    for i,start in enumerate([30,60]):
        counts=np.sum([e['hits'][i] for e in clips],axis=0)
        assert list(counts)==[report['all'][f'{start}-9'][arm]['tp'] for arm in ['v3','v4']]
        print(start,'better/same/worse',*[sum(np.sign(e['delta'][i])==k for e in clips) for k in [1,0,-1]])
    automatic=read(OUT/'automatic.json')
    if automatic:assert automatic['manifest']==report['manifest']
    metrics=automatic['all']['automatic']
    assert list(np.sum([v['totals'] for v in clips],axis=0))==[metrics[k]['tp'] for k in ('v3','fit','v4')]+[metrics['v4']['chains']]
    protected=read(OUT/'protected.json')
    assert protected['manifest']==report['manifest']
    for split in ['all','first12','other38']:automatic[split]['automatic'].update(protected[split]['automatic'])
    x=metrics['protected']
    assert list(np.sum([v['roll'] for v in clips],axis=0))==[x['tp'],x['chains'],x['true_edges'],metrics['v3']['true_edges'],metrics['v4']['true_edges'],x['verified']]
    data=dict(report=report,clips=clips,key=key[:10],automatic=automatic)
    print('example frames',sum(len(c['examples']) for c in clips))
    html=Path('geo4.html').read_text()
    write(VIEW/'index.html',html.replace('/*DATA*/null',compact(data).replace('</','<\\/')))
    print('validated 5000 frames')
if __name__=='__main__':main()
