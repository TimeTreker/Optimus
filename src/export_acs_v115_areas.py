"""Render separate offline correctness overlays. No network or training code called."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import io
import torch
import cv2
import numpy as np
import protect_acs_v115 as regions
from acs_staged import read,save,digest
from acs_v110_review import png

SOURCE=Path('/job')
TARGET=Path('/areas')
TMP=Path('/review')


def export(e):
    tag=e['tag']
    if e['name']=='dev':
        _,record=regions.compute((e,0))
        src=TMP
    else:
        record=catalog[tag]
        src=SOURCE
    blob=(src/'protect'/(tag+'.npz')).read_bytes()
    assert digest(blob)==record['checksum'] and record['sha']==e['sha']
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
        data=z['data']
        frame=z['frames']
    assert data.shape==(e['n'],2,20000)
    assert np.all(data[:,1][data[:,0]>0]==100)
    save(TARGET/(tag+'.json'),[[int(f),png(v[0])] for f,v in zip(frame,data,strict=True)])
    return record['counts']


def main():
    global catalog
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    m=read(SOURCE/'manifest.json')
    catalog=read(SOURCE/'protect/index.json')
    regions.catalog=read(SOURCE/'ego.json')
    regions.ROOT=TMP
    regions.raster=regions.roadside()
    jobs=m['dev']+[e for e in m['train'] if e['tag'] in catalog]
    assert len(jobs)==206
    totals=Counter()
    with ProcessPoolExecutor(max_workers=5,mp_context=get_context('fork')) as workers:
        for counts in workers.map(export,jobs):
            totals.update(counts)
    assert totals['frames']==49598
    save(TARGET/'index.json',dict(total=totals,layers=regions.LAYER))
    print('Overlays',totals)


if __name__=='__main__':main()
