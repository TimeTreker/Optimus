"""Export coarse SD road presence bits for the V1.14 viewer, without a model."""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
import json
import numpy as np


def main():
    catalog=json.loads(Path('/catalog.json').read_bytes())
    index=json.loads(Path('/index.json').read_bytes())
    tags=[r['tag'] for g in index['groups'].values() for r in g]
    assert len(set(tags))==len(tags)==206
    column=catalog['fields'].index('length')
    for tag in tags:
        meta=catalog['items'][tag]
        raw=(Path('/packets')/(tag+'.npz')).read_bytes()
        assert sha256(raw).hexdigest()==meta['packet']
        with np.load(BytesIO(raw),allow_pickle=False) as z:
            frame,cap,source,origin,road=[z[k] for k in ('frame','cap','source','origin','road')]
        assert road.shape==(meta['n'],32,len(catalog['fields']))
        rows=[]
        for j,t in enumerate(frame):
            if source[j]<0:
                assert origin[j]<0 and not road[j].any()
                bits=None
            else:
                assert j>0 and source[j]==frame[j-1]<t and origin[j]==cap[j-1]
                assert 0<cap[j]-origin[j]<=350000
                bits=''.join('1' if b else '0' for b in road[j,:,column]>0)
            rows.append([int(t),bits])
        dest=Path('/tiles')/(tag+'.json')
        dest.with_suffix('.tmp').write_text(json.dumps(rows,separators=(',',':')))
        dest.with_suffix('.tmp').replace(dest)
    print('SD tiles',len(tags))


if __name__=='__main__':main()
