"""Verify historical spawn approach for collection only, independent of METIS."""
from pathlib import Path
import numpy as np
from acs_native_data import read,load,ROOT
from route_acs_v153 import atomic

out=Path('/out55')
entries={e['tag']:e for e in read(ROOT/'manifest.json')['train']}
ids={}
for site in read(out/'corridors.json'):
    tag=site['tag']
    rows,_=load(entries[tag])
    xy=np.array(rows[0]['label_pose']['xyz_m'])
    way=np.array(site['road'])
    d=np.linalg.norm(way[:,:3]-xy,axis=1)
    i=int(np.argmin(d))
    print(tag,i,d[i])
    if d[i]<2. and i<=len(way)-25:
        ids[tag]=i
atomic(out/'start-index.json',ids)
