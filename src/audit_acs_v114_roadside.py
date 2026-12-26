"""Audit protected roadside area across V1.14 training clips. No training inputs are written."""
import hashlib
from collections import Counter
from pathlib import Path
import math
import cv2
import numpy as np
import json
from audit_acs_v114_buffer import roadside,read

WIDTHS=[0,4,6,8,10,12,16]
ROOT=Path('/stats')


def sample(entry):
    path=Path(entry['folder'])
    assert path.parent in (Path('/experts'),Path('/archive/train'),Path('/out/captures/train'))
    raw=(path/'samples.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==entry['sha']
    for line in raw.splitlines():
        row=json.loads(line)
        p=row['label_pose']
        yield int(row['frame']),*p['xyz_m'][:2],p['yaw_rad']


def main():
    cv2.setNumThreads(1)
    raw=Path('/manifest.json').read_bytes()
    index=read('/groups.json')
    assert hashlib.sha256(raw).hexdigest()==index['manifest'] and index['locked']==6
    m=json.loads(raw)
    assert m['locked']==6
    tags={t:g['id'] for g in index['groups'][:4] for t in g['tags']}
    assert len(tags)==163 and set(tags).isdisjoint(e['tag'] for e in m['dev'])
    clips=[(tags[e['tag']],e) for e in m['train'] if e['tag'] in tags]
    assert len(clips)==163
    raster=roadside()
    f,l=np.mgrid[:200,:100].reshape(2,-1)*.4-19.8
    core=(f>=-8)&(f<28)&(abs(l)<16)
    assert core.sum()==7200
    # Nominal model grids only. Neither position nor map truth enters the model.
    # No SD packet -> do not reduce any background weight.
    groups={str(k):Counter() for k in range(1,5)}
    for group,entry in clips:
        result=groups[str(group)]
        tiles=read('/tiles/'+entry['tag']+'.json')
        for (frame,x,y,yaw),(tag,bits) in zip(sample(entry),tiles,strict=True):
            assert frame==tag
            result['frames']+=1
            if bits is None or '1' not in bits:
                result['no_sd']+=1
                continue
            local=(np.frombuffer(bits.encode(),np.uint8).reshape(8,4)==48)
            background=local.repeat(25,axis=0).repeat(25,axis=1).astype('u1')
            dist=cv2.distanceTransform(background,cv2.DIST_L2,cv2.DIST_MASK_PRECISE).ravel()*.4
            c,s=math.cos(yaw),math.sin(yaw)
            col=np.rint((x+1200+c*f+s*l)*10).astype('i4')
            row=np.rint((y+1000+s*f-c*l)*10).astype('i4')
            assert row.min()>=0 and col.min()>=0 and row.max()<20000 and col.max()<24000
            semantic=raster[row,col]
            sw=semantic==1
            sh=semantic==2
            for prefix,scope in [('core',core),('full',True)]:
                areas={'sidewalk':sw&scope,'shoulder':sh&scope}
                result[prefix]+=7200 if prefix=='core' else 20000
                for key,z in areas.items():
                    result[prefix+'_'+key]+=int(np.count_nonzero(z))
                for width in WIDTHS:
                    outside=(dist>width+1e-5)&scope
                    field=prefix+'_'+str(width)
                    result[field]+=int(np.count_nonzero(outside))
                    for key,z in areas.items():
                        leftover=int(np.count_nonzero(outside&z))
                        result[field+'_'+key]+=leftover
                        result[field+'_'+key+'_frames']+=int(leftover>0)
    total=Counter()
    for key,record in groups.items():
        assert record['frames']==10000
        total.update(record)
        print(key,record['no_sd'],record['core_12_sidewalk'],record['core_12_shoulder'],flush=True)
    assert total['frames']==40000
    for field in ('core','full'):
        for width in WIDTHS:
            print(field,width,*(total[field+'_'+str(width)+suffix] for suffix in ('','_sidewalk','_shoulder')),flush=True)
    dest=ROOT/'training-coverage.json'
    dest.with_suffix('.tmp').write_text(json.dumps(dict(widths=WIDTHS,groups=groups,total=total)))
    dest.with_suffix('.tmp').replace(dest)


if __name__=='__main__':main()
