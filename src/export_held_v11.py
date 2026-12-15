"""Export all 44 held recording sequences with synchronized original front cameras."""
import base64
import gzip
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from topology_v5_data import OUT,read,atomic_json,digest
from audit_topology_v5 import compact,write,VIEW,cm
from cache_topology_v11 import data,ARCH
from refit_topology_v11 import LaneRefit,SUPPORT,LO,HI
import train_topology_v11 as train


def assignments(q,e,y,pos):
    a,b,d = train.match(q,y)
    c,h,s = train.match(q.astype('f8'),y)
    close = d<=1
    mapping = {int(k):int(j) for k,j in zip(a[close],b[close])}
    half = {int(k):int(j) for k,j in zip(c[s<=.5],h[s<=.5])}
    hits = [[int(u),int(v)] for u,v in np.argwhere(e)
            if u in mapping and v in mapping and pos[mapping[u],mapping[v]]]
    score = [len(mapping),len(half),len(hits)]
    return dict(center=cm(q),ref=[mapping.get(i,-1) for i in range(len(q))],
                near=[half.get(i,-1) for i in range(len(q))],links=hits,score=score)


@torch.inference_mode()
def main():
    train.bind()
    trained = LaneRefit.load(OUT/'best.pt')
    old = read(OUT/'held.json')
    assert old['checkpoint']==digest(OUT/'best.pt')
    split = read(OUT/'split.json')
    inv = read(ARCH/'inventory.json')
    frame = data('frame')
    paths = defaultdict(lambda:np.zeros((2,7),'i8'))
    clips,events = [],[]
    for entry,source in zip(split['routes'],inv['routes'],strict=True):
        if entry['split']!=3:
            continue
        i = len(clips)
        route = entry['route']
        root = Path(source['directory'])
        assert source['route']==route and root.name==route
        assert digest(root/'samples.jsonl')==source['samples_sha256']
        samples = [json.loads(line) for line in (root/'samples.jsonl').read_text().splitlines()]
        assert len(samples)==entry['end']-entry['begin']
        group = []
        counts = np.zeros((2,7),'i8')
        for j,s in enumerate(samples):
            ix = entry['begin']+j
            assert train.split[ix]==3 and frame[ix]==s['frame']
            q,x,e = train.observation(ix)
            delta,_ = trained(torch.from_numpy(x))
            candidate = np.where(x[:,SUPPORT,None]>0,np.clip(q+delta.numpy(),LO,HI),q).astype('f4')
            y,positive = train.truth(ix)
            a = assignments(q,e,y,positive)
            b = assignments(candidate,e,y,positive)
            for k,v in enumerate([a,b]):
                counts[k]+=[1,len(q),len(y),*v['score'],int(positive.sum())]
            diff = np.subtract(b['score'],a['score']).tolist()
            if any(diff):
                events.append(dict(clip=i,at=j,frame=s['frame'],diff=diff))
            photo = (root/s['files']['front']).read_bytes()
            assert photo.startswith(b'\xff\xd8') and photo.endswith(b'\xff\xd9')
            group.append(dict(a=a,b=b,y=cm(y),links=np.argwhere(positive).tolist(),
                            mask=[sum(1<<k for k,v in enumerate(t) if v) for t in x[:,SUPPORT]],
                            frame=s['frame'],img=base64.b64encode(photo).decode()))
        assert counts.tolist()==old['by_route'][i]
        paths[entry['path']]+=counts
        body = base64.b64encode(gzip.compress(compact(group).encode(),compresslevel=1,mtime=0)).decode()
        filename = 'held-%02d.js'%i
        write(VIEW/filename,'window.readRoute('+str(i)+',"'+body+'");')
        clips.append(dict(name=route,path=entry['path'],n=len(group),weather=source['weather'],file=filename,
                          diff=(counts[1,3:6]-counts[0,3:6]).tolist()))
        print('held',i+1,route,len(group))
    assert len(paths)==22 and sum(r['n'] for r in clips)==9857
    a = np.stack(list(paths.values()))
    diff = a[:,1]-a[:,0]
    draws = np.random.default_rng(151221).integers(0,len(paths),(10000,len(paths)))
    total = a[draws].sum(1)
    def stats(values):
        return np.quantile(values[:,1]-values[:,0],[.025,.975]).tolist()
    interval = dict(half=stats(total[:,:,4]),edges=stats(total[:,:,5]),
                    f1=stats(2*total[:,:,3]/(total[:,:,1]+total[:,:,2])),
                    recall=stats(total[:,:,5]/total[:,:,6]))
    raw = dict(clips=clips,events=events,interval=interval,paths={str(k):v.tolist() for k,v in paths.items()},
               improved=(diff>0).sum(0).tolist(),regressed=(diff<0).sum(0).tolist(),totals=old)
    atomic_json(OUT/'held-review.json',raw)
    print(interval)
    render()


def render():
    payload = read(OUT/'held-review.json')
    html = Path('holdout_v11.html').read_text()
    write(VIEW/'holdout.html',html.replace('/*DATA*/null',compact(payload).replace('</','<\\/')))


if __name__=='__main__':
    import sys
    if 'render' in sys.argv:
        render()
    else:
        main()
