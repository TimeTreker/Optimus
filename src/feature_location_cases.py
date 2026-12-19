"""Prepare the four extra comparator links after scoring all complete replays."""
from pathlib import Path
import sys
import numpy as np
from score_feature_location import ROOT, read, save

if __name__ == '__main__':
    for name in sys.argv[2:]:
        folder=ROOT/sys.argv[1]/name
        for sc,stat in read(folder/'summary.json')['scenarios'].items():
            pairs={k:[] for k in ['v4:road','v4:feature','odom:feature','road:full']}
            for c in stat['cases']:
                tag=c['tag']
                data=read(folder/(sc+'-'+tag+'.json'))
                ref=np.array([r[1][:2] for r in data])
                error={key:np.linalg.norm(np.array([r[3+i] for r in data])-ref,axis=1)
                       for i,key in enumerate(stat['methods'])}
                for k,items in pairs.items():
                    a,b=k.split(':')
                    g=error[a]-error[b]
                    items.append(dict(tag=tag,gain=float(g.mean()),best=[int(g.argmax()),float(g.max())],
                                      worst=[int(g.argmin()),float(g.min())]))
            save(folder/(sc+'-pairs.json'),pairs)
        print(name,'ready')
