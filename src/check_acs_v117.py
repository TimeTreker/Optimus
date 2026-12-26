"""Reconcile the original 61 and 253 cells with all three publication variants."""
import csv
from collections import Counter,defaultdict
from acs_staged import read,save,WEB
from acs_v111_review import decode


def main():
    root=WEB/'audit'
    rows=list(csv.DictReader((root/'cells.csv').open()))
    totals=defaultdict(Counter)
    paths=defaultdict(Counter)
    cache={}
    for r in rows:
        tag,i,j=r['tag'],r['index'],int(r['key'])
        if (tag,i) not in cache:
            d=read(WEB/'selective/g4'/tag/(i+'.json'))
            assert str(d['frame'])==r['frame']
            cache[tag,i]={n:decode(mask)&3 for n,mask in d['masks'].items()}
        states=cache[tag,i]
        assert states['guard'][j]==int(r['v15']) and states['previous'][j]==int(r['v16'])
        for n in ('uniform','raw','trial'):
            r[n]=int(states[n][j])
            changed=r[n]!=int(r['v16'])
            totals[r['kind']][n]+=int(changed)
            paths[r['kind']+':'+r['path']][n]+=int(changed)
        paths[r['kind']+':'+r['path']]['n']+=1
        totals[r['kind']]['n']+=1
    assert totals['shoulder']['n']==61 and totals['far_add']['n']==253
    with (root/'matched.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    save(root/'matched.json',dict(totals=totals,paths=paths))
    print(totals,paths)


if __name__=='__main__':main()
