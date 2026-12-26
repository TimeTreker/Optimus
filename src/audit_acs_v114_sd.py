"""How often do valid SD packets omit road support in the current 10 m tile?
Offline diagnosis only. The active V1.14 loss and model never read this file.
"""
from collections import Counter,defaultdict
import csv
import cv2
import numpy as np
from acs_v15 import cached
from acs_v15_priors import FIELDS
from audit_acs_v114 import read,save,OLD,ROOT,WEB,zones,decode

length=FIELDS.index('length')
i,j=np.mgrid[-5:6,-5:6]
disk=((i*i+j*j)<=25).astype('u1')


def main():
    cv2.setNumThreads(1)
    clips={e['tag']:e for e in read(ROOT/'manifest.json')['dev']}
    paths=read(OLD.parent/'final.json')['clips']
    known=set(map(int,read(WEB/'audit/report.json')['paths']))
    totals=defaultdict(Counter)
    rows=[]
    for rec in paths:
        tag=rec['tag']
        entry=clips[tag]
        frame,cap,priors=cached(tag,entry['sha'])
        assert len(frame)==entry['n']
        for index,p in enumerate(priors):
            sample=read(OLD/tag/f'{index}.json')
            assert frame[index]==sample['frame']
            c=Counter(n=1,valid=int(sample['valid']),prior=int(p is not None))
            if sample['valid'] and p is not None:
                assert 0<cap[index]-p.cap<=350000 and p.source<frame[index]
                t=decode(sample['fixed'])
                # The existing encoder averages segments in 8x4 ten-metre bins.
                # Compare native bins to a fixed two-metre dilation, without
                # approximating a lane boundary from a segment centroid.
                tiles=p.road.numpy()[:,length].reshape(8,4)>0
                area=tiles.repeat(25,axis=0).repeat(25,axis=1).astype('u1')
                wide=cv2.dilate(area,disk).ravel()>0
                sd=area.ravel()>0
                core=(t&32)>0
                valid=core&((t&3)!=0)
                free=core&((t&3)==1)
                occ=core&((t&3)==2)
                road=core&((t&4)>0)
                edge=core&((t&8)>0)
                low=np.zeros_like(core)
                for cell in sample['cells']:
                    if cell.get('raised') and cell['h']<.4:
                        low[cell['k']]=True
                assert low.sum()==sample['scores']['trial'].get('low',0)
                a=(decode(sample['masks']['moving'])&3)==2
                b=(decode(sample['masks']['trial'])&3)==2
                fp=valid&b&~occ
                focus,rim,far=zones(t)
                assert int(fp.sum())==sample['scores']['trial']['fp']
                c.update(paired=1,empty=int(not tiles.any()))
                for k,m in [('core',core),('road',road),('free',free),('edge',edge),('focus',focus),
                            ('road_occ',occ&road),('low',low),('pos',occ),('near',focus|rim),
                            ('far_fp',far&fp),('new_fp',fp&~a),('focus_fp',focus&fp),('in_bad',road&occ&((decode(sample['masks']['trial'])&3)==1))]:
                    c[k]=int(m.sum())
                    c[k+'_outside']=int((m&~sd).sum())
                    c[k+'_wide_outside']=int((m&~wide).sum())
                    c[k+'_affected']=int(c[k+'_outside']>0)
            for label in ['all',rec['split'],'path-'+str(entry['path'])]:
                totals[label].update(c)
            if rec['split']=='new':
                totals['diagnosed' if entry['path'] in known else 'other'].update(c)
            rows.append(dict(tag=tag,index=index,frame=sample['frame'],path=entry['path'],**c))
    assert len(rows)==9598 and totals['all']['valid']==9555
    path=WEB/'audit/sd-coverage.csv'
    with path.with_suffix('.tmp').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    path.with_suffix('.tmp').replace(path)
    save(WEB/'audit/sd-coverage.json',totals)
    print('paired',totals['all']['paired'],'/ valid',totals['all']['valid'])
    for k in ['core','road','free','road_occ','low','in_bad','edge','focus','far_fp','new_fp']:
        t=totals['all']
        print(k,t[k],t[k+'_outside'],t[k+'_wide_outside'],t[k+'_affected'])


if __name__=='__main__':main()
