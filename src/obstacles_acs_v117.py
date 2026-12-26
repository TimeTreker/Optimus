"""Decompose confirmed road obstacles independently of the model, by map semantics and delivery."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
from acs_v111_review import decode
from acs_staged import WEB,read,save


def main():
    val=WEB/'selective/validation'
    counts=defaultdict(Counter)
    zones=['unmapped','sidewalk','shoulder','parking','driving','border']
    detail=[]
    for route in read(WEB/'holdout.json')['entries']:
        tag=route['tag']
        area=read(WEB/'areas17'/(tag+'.json'))
        for r in read(val/tag/'frames.json'):
            if not r['valid'] or not r['scores']['trial'].get('raised'):continue
            i=r['index']
            assert r['frame']==area[i][0]
            d=read(val/tag/f'{i}.json')
            land=decode(area[i][1])
            masks=[decode(d['masks'][n])&3 for n in ('frozen','previous','trial')]
            measured=decode(d['probes']['confidence'])>0
            t=decode(d['fixed'])
            for q in d['cells']:
                if not q.get('raised'):continue
                k=q['k']
                assert t[k]&32 and t[k]&4 and (t[k]&3)==2
                y=[int(p[k]) for p in masks]
                terrain=zones[land[k]]
                arrival='measured' if measured[k] else 'adjacent_or_shifted' if r['fresh'] else 'late'
                detail.append(dict(tag=tag,frame=r['frame'],key=k,terrain=terrain,delivery=arrival,height=q['h'],
                       v14=y[0],v16=y[1],v17=y[2],separate=r['separate']))
                for name in ('all',terrain,arrival,tag,terrain+'-'+arrival):
                    counts[name].update(n=1,hit14=int(y[0]==2),hit16=int(y[1]==2),hit17=int(y[2]==2),
                         free17=int(y[2]==1),unknown17=int(y[2]==0),off17=int(y[2]==3),low=int(q['h']<.4))
    assert counts['all']['n']==1968 and counts['all']['hit17']==1919
    save(val/'obstacles.json',counts)
    with (val/'obstacles.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=detail[0])
        w.writeheader()
        w.writerows(detail)
    print({k:counts[k] for k in zones+['late','measured','adjacent_or_shifted']})
    print(next((r for r in detail if r['terrain']=='driving' and r['v17']==1),None))
    print(next((r for r in detail if r['v17']==1),None))


if __name__=='__main__':main()
