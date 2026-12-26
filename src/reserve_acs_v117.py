"""Select by reference evidence and route separation only. No prediction files."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import sys,json,cv2,torch
import numpy as np
from scipy.spatial import cKDTree
from acs_staged import ROOT,WEB,read,save,digest
from acs_v12_labels import table
import labels_acs_v112 as labels

BASE=ROOT/'holdout'
labels.DEST=BASE/'labels'


def track(e):
    with (Path(e['folder'])/'samples.jsonl').open() as f:
        return np.array([json.loads(line)['label_pose']['xyz_m'] for line in f])[::3]


def survey(e):
    ix=slice(e['begin'],e['end'])
    n=((table(False,'road')[ix]>0)&(table(False,'state')[ix]==2)).reshape(e['n'],-1).sum(1)
    pos=track(e)
    dist=tree.query(pos)[0]
    return dict(tag=e['tag'],path=e['path'],raw=int(n.sum()),ticks=int((n>0).sum()),near=round(float(dist.min()),3),
                overlap=round(float((dist<10).mean()),4),xyz=pos.tolist())


def ref(e):
    c=labels.run(e)
    rows=read(labels.DEST/(e['tag']+'.json'))['rows']
    ticks=sum(any(z.get('raised') for z in r['cells']) for r in rows)
    return dict(tag=e['tag'],path=e.get('path',e['tag']),n=e['n'],ticks=ticks,**c)


def screen(e):
    source=labels.Stream(e,0,hold=-1,drop=False)
    y=source.supervision
    hits=Counter()
    ticks=0
    for i in np.linspace(3,e['n']-4,12,dtype=int):
        if not y.usable[i]:continue
        _,c=labels.repair(y,i,labels.cloud(y.files[i]))
        hits.update(c)
        ticks+=int(c['confirmed']>0)
    pos=track(e)
    dist=tree.query(pos)[0]
    return dict(tag=e['tag'],path=e.get('path',e['tag']),n=e['n'],ticks=ticks,near=float(dist.min()),
                overlap=float((dist<10).mean()),xyz=pos.tolist(),**hits)


def expert_overlay(vis,regions,e):
    _,record=regions.compute((e,0))
    vis.catalog={e['tag']:record}
    vis.SOURCE=BASE
    return vis.export(e)


def fresh(used,db,rows):
    p1=read('/p1.json')
    pre=p1['train'][:336]+p1['cal'][:48]
    bad={e['sha'] for e in used}|{r['samples_sha256'] for r in pre}
    paths={e.get('path') for e in used}|{r['path_id'] for r in pre}
    tags={}
    for r in rows:
        if r['path'] not in paths:
            tags.setdefault(r['path'],r['tag'])
    return [e for e in db.values() if e['sha'] not in bad and (e['name']=='expert' or e['tag'] in tags.values())]


def main():
    global tree
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    m,ix=read(ROOT/'manifest.json'),read(WEB/'groups-10k.json')
    assert m['locked']==6
    db={e['tag']:e for e in m['train']}
    used=[db[t] for g in ix['groups'][:4] for t in g['tags']]+m['dev']
    seen={e.get('path') for e in used}
    sha={e['sha'] for e in used}
    pool=[e for e in m['train'] if e['name']=='scale' and e['path'] not in seen and e['sha'] not in sha and e['gaps']==0]
    if sys.argv[1]=='survey':
        tree=cKDTree(np.vstack([track(e) for e in used]))
        with ProcessPoolExecutor(max_workers=12,mp_context=get_context('fork')) as p:
            rows=list(p.map(survey,pool,chunksize=5))
        rows.sort(key=lambda r:(-r['ticks'],-r['raw'],r['tag']))
        save(BASE/'survey.json',rows)
        for d in [0,5,10,20,32,50]:
            sel=[r for r in rows if r['near']>=d]
            print(d,len(sel),len({r['path'] for r in sel if r['ticks']>=5}),[(r['path'],r['ticks'],r['raw']) for r in sel[:8]])
        return
    rows=read(BASE/'survey.json')
    candidates=fresh(used,db,rows)
    if sys.argv[1]=='lock':
        # Distinct recorded routes. No model outputs, losses or service priors.
        allowed={e['tag'] for e in candidates}
        records=[]
        paths=[]
        pos=np.vstack([track(e) for e in used])
        tree=cKDTree(pos)
        for x in read(BASE/'screen.json'):
            tag=x['tag']
            if x['overlap']>=.85 or not x['ticks']:continue
            assert tag in allowed
            a=read(BASE/(tag+'.json'))
            if a['ticks']<30 or a.get('confirmed',0)<50:continue
            records.append(dict(a,overlap=x['overlap']))
        result=[]
        for a in sorted(records,key=lambda x:(-x['ticks'],x['tag'])):
            tag=a['tag']
            e=db[tag]
            xyz=np.array([json.loads(row)['label_pose']['xyz_m'] for row in (Path(e['folder'])/'samples.jsonl').read_text().splitlines()])
            if any((p.query(xyz)[0]<10).mean()>=.85 for p in paths):continue
            paths.append(cKDTree(xyz))
            d=tree.query(xyz)[0]
            result.append(dict(a,sha=e['sha'],route=e['route'],label_hash=digest((labels.DEST/(tag+'.json')).read_bytes()),
                               separate=np.flatnonzero(d>=10).tolist()))
            if len(result)==12:break
        totals={k:sum(r.get(k,0) for r in result) for k in ('n','ticks','valid','low','confirmed','uncertain','corrected')}
        assert len({r['route'] for r in result})==len(result)==len({r['sha'] for r in result})
        print(len(result),totals,[r['tag'] for r in result])
        assert len(result)>=8 and totals['confirmed']>=1000 and totals['ticks']>=300
        assert not (BASE/'lock.json').exists()
        save(BASE/'lock.json',dict(entries=result,totals=totals,locked=6,excluded_p1=384,manifest=ix['manifest']))
        save(WEB/'holdout.json',dict(totals=totals,entries=[{k:v for k,v in e.items() if k not in ('separate','sha','label_hash')} for e in result],
                                     digest=digest((BASE/'lock.json').read_bytes())))
        return
    if sys.argv[1]=='areas':
        import protect_acs_v115 as regions
        import export_acs_v115_areas as vis
        from acs_v15 import cached
        regions.catalog=read(ROOT/'ego.json')
        if not (BASE/'ego').exists():(BASE/'ego').symlink_to('../ego')
        (BASE/'protect').mkdir(exist_ok=True)
        regions.ROOT=vis.TMP=BASE
        vis.TARGET=WEB/'areas17'
        vis.TARGET.mkdir(exist_ok=True)
        regions.raster=regions.roadside()
        for r in read(BASE/'lock.json')['entries']:
            e=db[r['tag']]
            frames,_,pk=cached(e['tag'],e['sha'])
            bits=[[int(f),None if p is None else ''.join(str(int(z)) for z in (p.road[:,regions.FIELDS.index('length')]>0))] for f,p in zip(frames,pk)]
            save(WEB/'audit/tiles'/(e['tag']+'.json'),bits)
            print(e['tag'],vis.export(dict(e,name='dev')) if e['name']!='expert' else expert_overlay(vis,regions,e))
        return
    if sys.argv[1]=='scan':
        tree=cKDTree(np.vstack([track(e) for e in used]))
        print('scan',len(candidates))
        # Populate immutable shared indexes before forking.
        from acs_v12_local import navigation
        navigation()
        with ProcessPoolExecutor(max_workers=22,mp_context=get_context('fork')) as p:
            result=[]
            for a in p.map(screen,candidates):
                result.append(a)
                if a.get('confirmed'):print(a['tag'],a['ticks'],a['confirmed'],round(a['overlap'],2))
                if len(result)%50==0:save(BASE/'screen.json',result)
        save(BASE/'screen.json',result)
        return
    if sys.argv[1]=='confirm':
        rows=read(BASE/'screen.json')
        rows=sorted([r for r in rows if r['ticks'] and r['overlap']<.85],key=lambda r:(-r['ticks'],-r['confirmed'],r['tag']))
        with ProcessPoolExecutor(max_workers=18,mp_context=get_context('fork')) as p:
            for a in p.map(ref,[db[r['tag']] for r in rows[:40]]):
                print(a,flush=True)
                save(BASE/(a['tag']+'.json'),a)
        return
    choices=[]
    for r in rows:
        if r['near']<2 or r['ticks']<4:continue
        if any(q['path']==r['path'] or cKDTree(q['xyz']).query(r['xyz'])[0].min()<2 for q in choices):continue
        choices.append(r)
        if len(choices)==40:break
    print('candidates',len(choices))
    with ProcessPoolExecutor(max_workers=18,mp_context=get_context('fork')) as p:
        for a in p.map(ref,[db[r['tag']] for r in choices]):
            print(a,flush=True)
            save(BASE/(a['tag']+'.json'),a)


if __name__=='__main__':main()
