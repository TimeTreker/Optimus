"""Render optional SD and road layers for added clips. Outputs only go to the viewer."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np,cv2,torch
from pathlib import Path
import protect_acs_v115 as areas
from acs_staged import ROOT,WEB,save,read
from acs_v15 import cached
from acs_v110_review import png

DISPLAY=ROOT/'display'
TILES=WEB/'audit/tiles'
OVERLAY=WEB/'areas-extra'


def render(e):
    name=e['tag']
    out=OVERLAY/(name+'.json')
    tiles=TILES/(name+'.json')
    if out.exists() and tiles.exists():return e['n']
    frames,_,pk=cached(name,e['sha'])
    bits=[[int(f),None if p is None else ''.join(str(int(z)) for z in (p.road[:,areas.FIELDS.index('length')]>0))]
          for f,p in zip(frames,pk)]
    save(tiles,bits)
    tag,rec=areas.compute((e,0))
    assert tag==name and rec['counts']['frames']==e['n']
    with np.load(DISPLAY/'protect'/(tag+'.npz'),allow_pickle=False) as z:
        assert np.array_equal(z['frames'],frames)
        save(out,[[int(f),png(row[0])] for f,row in zip(frames,z['data'],strict=True)])
    return len(frames)


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    (DISPLAY/'protect').mkdir(exist_ok=True,parents=True)
    if not (DISPLAY/'ego').exists():(DISPLAY/'ego').symlink_to('../ego')
    OVERLAY.mkdir(exist_ok=True)
    areas.catalog=read(ROOT/'ego.json')
    areas.ROOT=DISPLAY
    areas.raster=areas.roadside()
    db={e['tag']:e for e in read(ROOT/'manifest.json')['train']}
    todo=[db[t] for g in read(ROOT/'extended/plan.json')['groups'][4:] for t in g['tags']]
    total=0
    with ProcessPoolExecutor(max_workers=7,mp_context=get_context('fork')) as pool:
        for j,n in enumerate(pool.map(render,todo),1):
            total+=n
            if j%50==0:print(j,total,flush=True)
    assert total==400756
    save(WEB/'areas-extra/index.json',dict(clips=len(todo),frames=total))
