"""Pre-register the maximal disjoint single-pass extension. No inference or tuning."""
from collections import Counter,defaultdict,deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import random,sys,shutil,json,time,torch,cv2
import numpy as np
from scipy.spatial import cKDTree
from acs_shards import validate
from acs_v17 import route,windows
from acs_v15 import inputs
from acs_staged import ROOT,WEB,read,save,digest
import labels_acs_v112 as targets
from verify_acs_v117 import xyz

BASE=ROOT/'extended'
LABELS=BASE/'labels'
PLAN=BASE/'plan.json'
PROOF=BASE/'ready.json'


def plan():
    m=read(ROOT/'manifest.json')
    ix=validate(m,read(WEB/'groups-10k.json'))
    db={e['tag']:e for e in m['train']}
    locked=sum([read(Path(v)/'holdout/lock.json')['entries'] for v in ('/v117','/v130')],[])
    assert len(locked)==12 and m['locked']==6
    hold=[db[r['tag']] for r in locked]
    reserved=hold+m['dev']
    ids={route(e) for e in reserved}
    sha={e['sha'] for e in reserved}
    excluded={t for t,e in db.items() if e['sha'] in sha or route(e) in ids}
    assert excluded=={e['tag'] for e in hold}|{'scale-903'}
    groups=[]
    for g in ix['groups']:
        tags=[t for t in g['tags'] if t not in excluded]
        amounts={k:sum(db[t]['n'] for t in tags if db[t]['name']==k) for k in ['scale','expert']}
        groups.append(dict(id=g['id'],tags=tags,clips=len(tags),frames=sum(amounts.values()),**amounts))
    assert all(g['tags']==r['tags'] for g,r in zip(groups[:4],ix['groups'][:4]))
    tags=[t for g in groups for t in g['tags']]
    assert len(tags)==len(set(tags))==1798
    assert {db[t]['sha'] for t in tags}.isdisjoint(sha)
    assert not ({route(db[t]) for t in tags}&ids)
    size=sum(g['frames'] for g in groups)
    assert size==440756
    return m,db,dict(groups=groups,seed=ix['seed'],manifest=ix['manifest'],frames=size,excluded=sorted(excluded),
        reserved=[e['tag'] for e in hold],isolated=m['locked'],dev=sum(e['n'] for e in m['dev']))


def schedule(entries,seed):
    # Same round-robin route pairing as the first four groups. Preserve an
    # odd remainder as one single-window update rather than dropping it.
    byroute=defaultdict(list)
    queue=defaultdict(deque)
    for job in windows(entries,1,0,0):
        k,e,ep,a,b=job
        byroute[route(e)].append(k)
        queue[k].append(job)
    rng=random.Random(seed)
    odd=None
    if sum(map(len,byroute.values()))%2:
        longest=max(byroute,key=lambda k:len(byroute[k]))
        odd=byroute[longest].pop()
    blocks=list(byroute.values())
    rng.shuffle(blocks)
    ids=sum(blocks,[])
    n=len(ids)//2
    assert 2*n==len(ids) and max(map(len,blocks))<=n
    left,right=ids[:n],ids[n:]
    for i in range(n):
        j=rng.randrange(n)
        if route(entries[left[i]])!=route(entries[right[j]]) and route(entries[left[j]])!=route(entries[right[i]]):
            right[i],right[j]=right[j],right[i]
    pairs=list(zip(left,right));rng.shuffle(pairs)
    if odd is not None:pairs.append((odd,))
    out=[tuple(queue[i].popleft() for i in row) for row in pairs]
    assert not any(queue.values())
    pos=Counter()
    for row in out:
        assert len({route(t[1]) for t in row})==len(row)
        for k,e,ep,a,b in row:
            assert pos[k]==a and 0<b-a<=10
            pos[k]=b
    assert all(pos[i]==e['n'] for i,e in enumerate(entries))
    return out


def label(e):
    t=e['tag']
    assert (ROOT/'packets'/f'{t}.npz').is_file()
    file=LABELS/(t+'.json')
    if not file.is_file():targets.run(e)
    d=read(file)
    assert d['sha']==e['sha'] and d['tag']==t and len(d['rows'])==e['n']
    return t,digest(file.read_bytes()),len(d['rows'])


def main():
    torch.set_num_threads(1);cv2.setNumThreads(1)
    m,db,info=plan()
    BASE.mkdir(exist_ok=True)
    LABELS.mkdir(exist_ok=True)
    targets.DEST=LABELS
    catalog,_=inputs()
    entries=[]
    for g in info['groups'][4:]:
        items=[db[t] for t in g['tags']]
        assert all(catalog[e['tag']]['sha']==e['sha'] for e in items)
        seq=schedule(items,info['seed']+g['id'])
        g['updates']=len(seq)
        g['odd']=len(seq[-1])==1
        entries.extend(items)
    assert len(entries)==1635 and sum(e['n'] for e in entries)==400756
    if PLAN.exists():assert read(PLAN)==info
    else:save(PLAN,info)
    save(WEB/'extended-plan.json',info)
    print('PLAN',len(entries),info['frames'],sum(g.get('updates',0) for g in info['groups']),flush=True)
    for e in [db[t] for g in info['groups'][:4] for t in g['tags']]+m['dev']:
        src=ROOT/'labels'/(e['tag']+'.json')
        assert read(src)['sha']==e['sha']
        if not (LABELS/src.name).exists():shutil.copyfile(src,LABELS/src.name)
    hashes={};total=0
    def progress(status):
        save(WEB/'expanded-data.json',dict(phase=status,done=len(hashes),clips=len(entries),frames=total,total=400756,updated=time.time()))
    progress('preparing')
    with ProcessPoolExecutor(max_workers=10,mp_context=get_context('fork')) as pool:
        for t,d,n in pool.map(label,entries):
            hashes[t]=d
            total+=n
            if len(hashes)%10==0:progress('preparing')
            if len(hashes)%100==0:print('LABELS',len(hashes),total,flush=True)
    assert total==400756
    progress('geography')
    # Offline proximity only. Never export position coordinates into training inputs.
    coords=np.vstack([xyz(db[t]) for g in info['groups'] for t in g['tags']])
    assert len(coords)==info['frames']
    tree=cKDTree(coords)
    parts={}
    for t in info['reserved']+[e['tag'] for e in m['dev']]:
        e=db.get(t) or next(r for r in m['dev'] if r['tag']==t)
        near=tree.query(xyz(e))[0]
        parts[t]=np.flatnonzero(near>=10).tolist()
    save(BASE/'separate.json',parts)
    save(PROOF,dict(plan=digest(PLAN.read_bytes()),labels=hashes,frames=total,
                    sources={s:digest(Path(s).read_bytes()) for s in ('scope_acs_v131.py','labels_acs_v112.py','acs_v113_loss.py')}))
    progress('ready')
    print('READY',total,len(hashes),flush=True)


if __name__=='__main__':main()
