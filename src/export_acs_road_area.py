"""Verify same-frame road masks before exporting per-frame area evidence."""
import argparse
import base64
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def load(path):
    return json.loads(path.read_text())


def ratio(a,b):
    return round(a/b,8) if b else None


def verify(root,group,version,expected):
    key=str(version)+('' if group==4 else f'-g{group}')
    rows=load(root/f'counts{key}.json')
    model=load(root/f'model{key}.json')
    assert (model['group'],model['model'])==(group,str(version))
    source={}
    seen=set()
    total=Counter()
    for r in rows:
        tag,frame,c=r['tag'],r['frame'],r['counts']
        identity=(tag,frame,r['index'])
        assert identity not in seen
        seen.add(identity)
        if tag not in source:
            source[tag]=load(root/f'area{key}-{tag}.json')
        record=source[tag][str(frame)]
        pixels=cv2.imdecode(np.frombuffer(base64.b64decode(record['mask']),dtype=np.uint8),0)
        assert pixels.shape==(200,100)
        valid=(pixels&4)>0
        assert bool(valid.any())==record['valid']==bool(c)
        ref=((pixels&1)>0)&valid
        pred=((pixels&2)>0)&valid
        bits=np.packbits(np.stack([ref,valid])).tobytes()
        assert expected.setdefault(identity,bits)==bits,(key,identity)
        if not c:continue
        g,p,h,u=[int(x.sum()) for x in (ref,pred,ref&pred,ref|pred)]
        for k,n in zip(('gt','pred','tp','union'),(g,p,h,u)):
            assert c['road'+k]==record[k]==n
        total.update(c)
        total['n']+=1
        yield [group,'1.'+str(version-10),tag,frame,r['index'],ratio(h,u),ratio(h,g),ratio(p-h,p),
               *(round(.16*x,2) for x in (g,p,h,g-h,p-h)),
               c['alloccupiedgt'],c['alloccupiedtp'],c['allfalse_free']]
    assert len(seen)==len(expected)==904 and total['n']==900 and len(source)==4
    s=model['results']['overall']
    assert s['n']==total['n']
    assert s['road']==total['roadtp']/total['roadunion']
    assert s['road_coverage']==total['roadtp']/total['roadgt']
    assert abs(s['road_spill']-(total['roadpred']-total['roadtp'])/total['roadpred'])<1.e-10


def export(root,groups,out):
    cv2.setNumThreads(1)
    writer=csv.writer(out)
    writer.writerow(['group','version','clip','frame','index','road_iou','road_coverage','road_spill',
                     'reference_m2','predicted_m2','overlap_m2','missed_m2','extra_m2',
                     'occupied_cells','occupied_hits','occupied_as_free'])
    expected={}
    for group in groups:
        for version in (17,18,19):
            writer.writerows(verify(root,group,version,expected))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--groups',nargs='+',type=int,default=[1,2,3,4])
    args=parser.parse_args()
    export(args.folder,args.groups,sys.stdout)
