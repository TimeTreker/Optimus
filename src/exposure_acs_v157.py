"""Reconstruct the supervision actually seen by the optimizer, preserving block resets."""
import numpy as np
from collections import Counter
from data_acs_v157 import WEB,WINDOW,archived,legacy,fresh,traffic,read
from route_acs_v153 import atomic


def labels():
    result={}
    streams=[archived('train'),archived('train','wait'),legacy('train'),
             fresh('train'),traffic('train')]
    for stream in streams:
        for c in stream:
            tag=c.e['tag']
            v=np.array([float(f.ego[0])*12 for f in c.steps])
            x=c.labels[:,1,0]
            valid=c.valid[:,1]
            masks=dict(stop=(v<.45)&valid&(abs(x)<.1),launch=(v<.45)&valid&(x>=.5),
                       slow=(v>=.45)&(v<2)&valid,still=v<.05)
            if tag in result:
                assert all(np.array_equal(m,result[tag][k]) for k,m in masks.items())
            result[tag]=masks
    return result


def run():
    gate=read(WEB/'milestone.json')
    assert gate['frozen']
    targets=labels()
    total=Counter()
    unique={k:set() for k in ['frames','stop','launch','slow','still','after_wait']}
    rounds=[]
    for i in range(1,gate['round']+1):
        rows=read(WEB/('round-%02d.json'%i))['steps']
        counts=Counter()
        cursor=None
        span=0
        for r in rows:
            tag,start=r['clip'],r['start']
            if r['prior']:
                assert cursor==(tag,start)
            else:
                span=0
            masks=targets[tag]
            for j in range(start,start+WINDOW):
                span=span+1 if masks['still'][j] else 0
                keys=['frames']+[k for k,m in masks.items() if m[j]]
                if span>=10 and 'launch' in keys:keys.append('after_wait')
                counts.update(keys)
                for k in keys:unique[k].add((tag,j))
            cursor=(tag,start+WINDOW)
        rounds.append(dict(round=i,**counts))
        total.update(counts)
    info=dict(rounds=rounds,total=total,unique={k:len(v) for k,v in unique.items()})
    atomic(WEB/'exposure.json',info)
    print(info)


if __name__=='__main__':
    run()
