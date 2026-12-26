"""Predeclare a supplementary cohort before any model output is inspected."""
import json,shutil
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from acs_staged import ROOT,WEB,read,save,digest
from verify_acs_v117 import xyz
from acs_v12_labels import Stream

P=Path('/v117/holdout')
BASE=ROOT/'holdout'


def main():
    m=read(ROOT/'manifest.json')
    ix=read(WEB/'groups-10k.json')
    p1=read('/p1.json')
    assert m['locked']==ix['locked']==6
    seen=p1['train'][:336]+p1['cal'][:48]
    db={e['tag']:e for e in m['train']}
    used=[db[t] for g in ix['groups'][:4] for t in g['tags']]+m['dev']+[db[e['tag']] for e in read(P/'lock.json')['entries']]
    bad={e['sha'] for e in used}|{e['samples_sha256'] for e in seen}
    ids={e['path'] for e in used if 'path' in e}|{e['path_id'] for e in seen}
    old=cKDTree(np.vstack([xyz(e) for e in used]))
    pool=[]
    for s in read(P/'screen.json'):
        tag=s['tag']
        e=db[tag]
        if e['sha'] in bad or e.get('path') in ids or not (P/(tag+'.json')).is_file():continue
        info=read(P/(tag+'.json'))
        if info.get('confirmed',0)<10:continue
        a=xyz(e)
        dist=old.query(a)[0]
        if (dist<10).mean()>=.85:continue
        r=read(P/'labels'/(tag+'.json'))
        assert r['sha']==e['sha']
        # No selection by model outcome, confidence or individual scheduling failures.
        pool.append((info,a,dist))
    selected=[]
    tracks=[]
    for info,a,dist in sorted(pool,key=lambda t:(-t[0]['ticks'],t[0]['tag'])):
        if any((p.query(a)[0]<10).mean()>=.85 for p in tracks):continue
        tag=info['tag']
        e=db[tag]
        target=BASE/'labels'/(tag+'.json')
        shutil.copyfile(P/'labels'/(tag+'.json'),target)
        tracks.append(cKDTree(a))
        selected.append(dict(info,sha=e['sha'],route=e['route'],label_hash=digest(target.read_bytes()),
                         separate=np.flatnonzero(dist>=10).tolist(),overlap=float((dist<10).mean())))
        if len(selected)==6:break
    assert selected
    totals={k:sum(r.get(k,0) for r in selected) for k in ('n','ticks','valid','low','confirmed','uncertain','corrected')}
    print('new clips',[(e['tag'],e['n'],round(e['overlap'],3)) for e in selected],totals)
    assert not (BASE/'lock.json').exists()
    save(BASE/'lock.json',dict(entries=selected,totals=totals,locked=6,manifest=ix['manifest']))
    save(WEB/'holdout.json',dict(entries=[{k:v for k,v in r.items() if k not in ('sha','separate','label_hash')} for r in selected],
        digest=digest((BASE/'lock.json').read_bytes()),totals=totals))


if __name__=='__main__':main()
