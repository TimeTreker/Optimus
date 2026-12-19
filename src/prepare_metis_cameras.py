"""Export synchronized RGB only for the replay UI. No training or model inputs."""
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from prepare_metis_horizon import PARENT_RUN,WEB,ROOT,CAMERAS,jobs,warm_files,read,atomic_json
from town15_scene_targets import require_van
from prepare_fusion5k import RIG


def export(entry):
    src=Path(entry['folder'])
    meta=read(src/'manifest.json')
    require_van(meta)
    assert np.allclose(meta['calibration']['lidar']['mount']['xyz_m'],RIG['lidar']['mount']['xyz_m'])
    raw=(src/'samples.jsonl').read_bytes()
    assert sha256(raw).hexdigest()==entry['sha']
    rows=[json.loads(line) for line in raw.splitlines()]
    if 'original' in entry:
        lookup={r['frame']:r for r in rows}
        rows=[lookup[k] for k in entry['original']]
    prefix={'held':'path','fresh':'expert','old':'old'}[entry['name']]
    tag=prefix+'-'+str(entry['index'])
    previous=PARENT_RUN/'viewer'/'full'
    frames=read(previous/(tag+'.json'))
    assert [r['frame'] for r in rows]==[r['frame'] for r in frames]
    names=[f['image'] for f in frames]
    assert all(Path(f).name==f and f.endswith('.jpg') for f in names)
    drift=max(abs(r['capture_times_s'][k]-r['sim_time_s']) for r in rows for k in CAMERAS)
    assert drift<1.e-5
    hashes=sha256()
    for k in CAMERAS:
        for p,frame,f in zip(warm_files(src,rows,k),frames,names,strict=True):
            assert p.parent==src/k and int(p.stem)==frame['frame']
            payload=p.read_bytes()
            im=cv2.imdecode(np.frombuffer(payload,dtype='u1'),cv2.IMREAD_COLOR)
            assert im is not None and im.shape==(270,480,3)
            hashes.update(sha256(payload).digest())
            path=previous/f if k=='front' else WEB/'cameras'/k/f
            if k!='front' and not path.is_file():
                tmp=path.with_suffix(f'.{os.getpid()}.tmp')
                tmp.write_bytes(payload)
                tmp.replace(path)
            assert path.read_bytes()==payload,(k,tag,f)
    return tag,names,drift,hashes.hexdigest()


def build(trial):
    os.nice(5)
    cv2.setNumThreads(1)
    for k in ('left','right','rear'):
        (WEB/'cameras'/k).mkdir(parents=True,exist_ok=True)
    entries=[e for e in jobs('preview' if trial else 'sample') if e['name']!='dev']
    catalog={}
    names=set()
    maximum=0.
    with mp.get_context('fork').Pool(4) as pool:
        for j,(tag,files,drift,digest) in enumerate(pool.imap_unordered(export,entries)):
            assert not names.intersection(files) and len(files)==len(set(files))
            names.update(files)
            maximum=max(maximum,drift)
            catalog[tag]=dict(frames=len(files),sha256=digest)
            if j%5==0:
                print('同步四路相机',j+1,len(entries),len(names))
    assert len(names)==(945 if trial else 27661)
    report=dict(clips=catalog,frames=len(names),images=len(names)*4,channels=CAMERAS,max_time_error_s=maximum)
    atomic_json(ROOT/('preview-cameras.json' if trial else 'cameras.json'),report)
    print('已核对四路图像与时间戳',len(names),maximum)


if __name__=='__main__':
    assert sys.argv[1] in ('preview-cameras','cameras')
    build(sys.argv[1]=='preview-cameras')
