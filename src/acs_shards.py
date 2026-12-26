"""Whole-clip partitions for Town15. Only store indices into the immutable manifest."""
from collections import Counter
from pathlib import Path
import numpy as np
from acs_native_data import ROOT,read,save,digest

SIZE=10000
GROUPS=ROOT/'groups-10k'
INDEX=GROUPS/'index.json'
WEB=ROOT/'web'
TOTAL=444877


def frames(items):
    return sum(e['n'] for e in items)


def possibilities(items):
    # Prefix subset sums, represented by the reachable bits 0..10000.
    masks=[1]
    cap=(1<<(SIZE+1))-1
    for entry in items:
        masks.append((masks[-1]|(masks[-1]<<entry['n']))&cap)
    return masks


def subset(items,masks,want):
    if not (masks[-1]>>want)&1:
        raise ValueError('unreachable clip budget')
    chosen=[]
    for i in reversed(range(len(items))):
        if not (masks[i]>>want)&1:
            chosen.append(items[i]['tag'])
            want-=items[i]['n']
    assert want==0
    return set(chosen)


def partition(ordered):
    # Preserve the longest possible initial baseline prefix, including every
    # optimizer step already applied at migration time.
    first=[]
    used=0
    for e in ordered:
        if used+e['n']>SIZE:
            break
        first.append(e)
        used+=e['n']
    while first:
        need=SIZE-used
        if not need:
            break
        tail=ordered[len(first):]
        exact=next((e for e in tail if e['n']==need and e['name']=='expert'),None)
        if exact:
            first.append(exact)
            break
        used-=first.pop()['n']
    assert frames(first)==SIZE
    groups=[first]
    taken={e['tag'] for e in first}
    rest=[e for e in ordered if e['tag'] not in taken]
    while frames(rest)>SIZE:
        p=[e for e in rest if e['name']=='scale']
        q=[e for e in rest if e['name']=='expert']
        target=round(SIZE*frames(q)/frames(rest))
        for width in (1,2,4,100):
            a,b=p[:56*width],q[:16*width]
            pm,qm=possibilities(a),possibilities(b)
            # Stay close to the remaining expert proportion. A larger candidate
            # pool handles the last groups and avoids cutting a recording.
            feasible=[x for x in range(max(0,target-130),min(SIZE,target+130)+1)
                      if (qm[-1]>>x)&1 and (pm[-1]>>(SIZE-x))&1]
            if feasible:
                x=min(feasible,key=lambda u:abs(u-target))
                take=subset(a,pm,SIZE-x)|subset(b,qm,x)
                break
        else:
            raise ValueError('cannot pack remaining whole clips')
        group=[e for e in rest if e['tag'] in take]
        assert frames(group)==SIZE
        groups.append(group)
        rest=[e for e in rest if e['tag'] not in take]
    if rest:
        groups.append(rest)
    return groups


def quick_set(dev):
    # Select by label density only, before any model scoring. Distinct paths
    # prevent duplicated drives of the same route dominating the quick check.
    from acs_v12_labels import table
    link=table(False,'lane_links')
    unique={}
    for e in dev:
        if e['path'] not in unique:
            pos=link[e['begin']:e['end'],1]
            unique[e['path']]=(float(pos.sum())/e['n'],e)
    seq=sorted(unique.values(),key=lambda x:(x[0],x[1]['tag']))
    return [seq[int((i+.5)*len(seq)/4)][1] for i in range(4)]


def validate(m,index):
    assert m['locked']==6 and sum(e['n'] for e in m['dev'])==9598
    train={e['tag']:e for e in m['train']}
    dev={e['tag']:e for e in m['dev']}
    assert len(train)==1811 and len(dev)==43
    assert len({e['sha'] for e in m['train']+m['dev']})==1854
    assert index['manifest']==digest((ROOT/'manifest.json').read_bytes())
    assert index['size']==SIZE and index['total']==TOTAL and index['locked']==6
    assert [g['id'] for g in index['groups']]==list(range(1,46))
    assert [g['frames'] for g in index['groups']]==[SIZE]*44+[4877]
    assert Counter(t for g in index['groups'] for t in g['tags'])==Counter(train.keys())
    assert not set(train).intersection(dev)
    check=[dev[t] for t in index['quick']]
    assert len(check)==len({e['path'] for e in check})==4 and frames(check)==index['quick_n']
    for g in index['groups']:
        items=[train[t] for t in g['tags']]
        assert g['frames']==frames(items) and len(items)==g['clips']
        assert g['expert']==frames(e for e in items if e['name']=='expert')
        assert g['scale']==g['frames']-g['expert']
        assert all(e['end']-e['begin']==e['n'] for e in items)
    return index


def create():
    from acs_staged import protocol,v12
    m,ref=protocol()
    ordered=v12.base.order(1)
    groups=partition(ordered)
    quick=quick_set(m['dev'])
    index=dict(manifest=ref['manifest'],size=SIZE,total=TOTAL,locked=6,
               seed=ref['seed'],quick=[e['tag'] for e in quick],quick_n=frames(quick),groups=[])
    for i,items in enumerate(groups,1):
        expert=frames(e for e in items if e['name']=='expert')
        index['groups'].append(dict(id=i,frames=frames(items),clips=len(items),
              expert=expert,scale=frames(items)-expert,tags=[e['tag'] for e in items]))
    validate(m,index)
    if INDEX.exists():
        assert read(INDEX)==index
    GROUPS.mkdir(exist_ok=True)
    for g in index['groups']:
        save(GROUPS/f"group-{g['id']:03d}.json",dict(manifest=index['manifest'],**g))
    save(INDEX,index)
    save(WEB/'groups-10k.json',index)
    experts=[g['expert'] for g in index['groups'][:-1]]
    print('Verified:',len(groups),sum(g['frames'] for g in index['groups']),
          'expert range',min(experts),max(experts),'dev',index['quick'],index['quick_n'])
    for g in (index['groups'][0],index['groups'][-1]):
        print(g)


def grouped_order(m,index,epoch):
    # The membership is fixed. Shuffle whole groups and their clips only
    # after the first pass. Keep the smaller remainder at the end.
    entries={e['tag']:e for e in m['train']}
    rng=np.random.default_rng(index['seed']+epoch)
    groups=index['groups']
    if epoch>1:
        groups=[groups[int(i)] for i in rng.permutation(len(groups)-1)]+groups[-1:]
    jobs=[]
    for g in groups:
        tags=g['tags'] if epoch==1 else rng.permutation(g['tags']).tolist()
        jobs.extend(entries[t] for t in tags)
    return jobs,groups


if __name__=='__main__':
    create()
