"""Replay cached causal sensor packets. No reference data or training labels mounted."""
from multiprocessing import Pool
import sys
import json
import time
from pathlib import Path
import numpy as np
from feature_location import Fusion,RoadCorrelation
from replay_topology_location import corrupt, ARMS


def read(file):
    return json.loads(Path(file).read_bytes())


def replay(task):
    clip,mode=task
    tag=clip['tag']
    data=read('/inputs/'+tag+'.json')
    prior=read('/previous/'+mode+'-'+tag+'.json')
    signals=read(sensor/(tag+'.json'))
    prob=np.load(sensor/(tag+'.npy'),mmap_mode='r')
    node=Fusion(roads,guarded='initial' not in sys.argv,consensus='consensus' in sys.argv[3:])
    result=[]
    for msg,b,g,q in zip(corrupt(data,clip['path'],mode),prior,signals,prob,strict=True):
        start=time.perf_counter()
        row=node.integrate(msg,b,g,q)
        row['ms']=round((time.perf_counter()-start)*1000,5)
        result.append(row)
    assert len(result)==clip['n']
    with (dest/(mode+'-'+tag+'.json')).open('x') as stream:
        json.dump(result,stream,allow_nan=False,separators=(',',':'))
    return tag,mode,len(result)


if __name__=='__main__':
    assert not Path('/references').exists()
    clips=read('/manifest.json')['clips']
    if 'pilot' in sys.argv:
        clips=clips[:2]
    roads=RoadCorrelation(read('/roads.json'))
    sensor=Path('/runexp')/sys.argv[2]
    dest=Path('/runexp')/sys.argv[1]
    dest.mkdir()
    with Pool(9) as pool:
        done=list(pool.imap_unordered(replay,[(c,m) for c in clips for m in ARMS]))
    print(len(done),sum(c[2] for c in done),flush=True)
    (dest/'complete.json').write_text(json.dumps(done))
