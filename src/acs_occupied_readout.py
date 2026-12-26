"""Check how often readouts can see occupied cells that the native head calls free."""
from pathlib import Path
import base64
import json
from collections import Counter
import cv2
import numpy as np


def decode(data):
    pic=cv2.imdecode(np.frombuffer(base64.b64decode(data),dtype=np.uint8),0)
    assert pic.shape==(200,100)
    return pic


def check(folder,version):
    raw=folder/f'readout{version}'
    clips={}
    difficult=Counter()
    for frame in json.loads((raw/'frames.json').read_text()):
        if not frame['valid']:continue
        tag=frame['tag']
        row=json.loads((raw/tag/(str(frame['index'])+'.json')).read_text())
        gt=decode(row['truth'])
        native=decode(row['native'])
        seen=(gt&128)>0
        occupied=seen&((gt&32)>0)
        wrong=occupied&((native&16)>0)
        miss=occupied&((native&32)==0)
        counts=Counter(occupied=int(occupied.sum()),miss=int(miss.sum()),error=int(wrong.sum()),
                       on_road=int((wrong&((gt&1)>0)).sum()),frames=int(wrong.any()))
        for k in ('sensor','fused','spatial'):
            occ=(decode(row[k])&32)>0
            counts[k+'_on_error']=int((occ&wrong).sum())
            counts[k+'_on_miss']=int((occ&miss).sum())
            counts[k+'_true']=int((occ&occupied).sum())
            counts[k+'_all']=int((occ&seen).sum())
        for name in ('overall',tag):
            clips.setdefault(name,Counter()).update(counts)
        if counts['error']:difficult[f"{tag}/{frame['frame']}"]=counts['error']
    raw_score=json.loads((folder/f'model{version}.json').read_text())['results']['overall']['all']
    assert clips['overall']['error']==raw_score['false_free_count']
    assert clips['overall']['occupied']==raw_score['occupied_count']
    return dict(clips=clips,largest=difficult.most_common(10))


if __name__=='__main__':
    import sys
    cv2.setNumThreads(1)
    print(json.dumps({v:check(Path(sys.argv[1]),v) for v in ('18','19')}))
