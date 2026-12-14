"""Matched/unmatched lane diagnosis. No truth used by memory."""
import gzip,json
from pathlib import Path
import numpy as np

def summarize(a):
    def binning(x,limits):
        rows=[]
        for i in range(len(limits)+1):
            ids=np.digitize(x,limits)==i
            if ids.any():rows.append([int(ids.sum()),int(a[ids,0].sum()),round(100*float(a[ids,0].mean()),1)])
            else:rows.append([])
        return rows
    return {key:dict(cuts=cuts,rows=binning(a[:,i],cuts)) for i,(key,cuts) in enumerate([
        ('confidence',[.25,.4,.5,.6,.7,.8,.9]),('age',[.05,.15,.25]),('support',[2,3,6,12]),
        ('length',[2,5,12,20]),('width',[2.5,3.,3.25,3.5,4.,5.]),('other_lane_dist',[.5,1.,1.5,2.5,4.]),
        ('width_variation',[.1,.3,.6,1.]),('known_link',[1,2,4]),('max_turn',[.05,.1,.2,.35,.6]),
        ('sigma',[.2,.25,.3,.4,.5])],1)}
def run():
    rows=[[],[]]
    for c in range(50):
        with gzip.open('/v3/stable-%02d.gz'%c,'rt') as f:frames=json.load(f)
        for j in (9,19,29,39,59,69,89,99):
            f=frames[j]
            g=f['now'];lanes=g['lanes']
            if not lanes:continue
            p=np.asarray([l['p'] for l in lanes])*.01
            a=np.asarray([l['left'] for l in lanes])*.01
            b=np.asarray([l['right'] for l in lanes])*.01
            width=np.linalg.norm(a-b,axis=-1)
            diff=np.diff(p,axis=1)
            size=np.linalg.norm(diff,axis=-1)
            u=diff/np.maximum(.01,size[...,None])
            turn=np.linalg.norm(np.diff(u,axis=1),axis=2).max(1)
            distance=np.linalg.norm(p[:,None]-p[None],axis=-1).mean(-1);np.fill_diagonal(distance,100.)
            for i,l in enumerate(lanes):
                rows[int(f['blocked'])].append([int(l['ref']>=0),l['c'],l['age'],l['n'],size[i].sum(),
                    np.median(width[i]),distance[i].min(),width[i].std(),sum(l['id'] in e for e in g['links']),turn[i],l['s']])
    out={name:summarize(np.asarray(row)) for name,row in zip(['normal','masked'],rows)}
    Path('/align/probe.json').write_text(json.dumps(out))
    print([len(row) for row in rows])
if __name__=='__main__':run()
