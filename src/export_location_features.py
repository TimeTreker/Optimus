"""Export prior-free feature constraints, SD logits and quality readouts for matching."""
import json
import sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import cv2
import torch
from location_quality import Quality
from topology_location import decode
from location_feature_memory import FeatureMemory
from sd_location_head import features, encoder, RoadHead, BASE_SHA

ROOT = Path('/runexp')
GUARDED = '41a4ac0cb45fdebc4fc5d6ff25f672db1f39fcac235ff4197780f22e46b45a7c'


def read(p):
    return json.loads(Path(p).read_bytes())


def process(c):
    tag = c['tag']
    stream = read('/inputs/'+tag+'.json')
    assert len(stream)==c['n'] and all(r['mission_id']==tag for r in stream)
    with np.load('/guarded/'+tag+'.features.npz',allow_pickle=False) as z:
        assert z['source'].item()==c['sha'] and z['model'].item()==GUARDED
        assert np.array_equal(z['frame'],[r['frame'] for r in stream])
        obs,alpha=z['observed'].astype('f4'),z['alpha'].astype('f4')
        assert np.isfinite(obs).all() and np.isfinite(alpha).all()
    with np.load('/shards/'+tag+'.npz',allow_pickle=False) as z:
        assert z['sha'].item()==c['sha'] and 'labels' not in z
        grid = z['grid']
    assert len(grid)==len(stream)
    memory = FeatureMemory()
    quality = Quality(ROOT/'fit/quality.npz')
    rows = []
    for msg,measurement,a,raster in zip(stream,obs,alpha,grid,strict=True):
        t,frame = msg['sim_time_s'],msg['frame']
        matches = memory.update(msg,measurement,a)
        points,edges = decode(msg['bev'],frame,t)
        output = quality.observe(points,edges,raster,memory.local,t,frame,tag)
        output.update(edges=edges.tolist(),matches=matches)
        rows.append(output)
    with (folder/(tag+'.json')).open('x') as f:
        json.dump(rows,f,allow_nan=False,separators=(',',':'))
    return tag,sum(bool(r['matches']) for r in rows),sum(any(np.any(m['delta']) for m in r['matches']) for r in rows)


@torch.inference_mode()
def infer(clips):
    torch.set_num_threads(6)
    wide = encoder()
    ckpt = torch.load(ROOT/'fit/best.pt',map_location='cpu',weights_only=True)
    assert ckpt['base']==BASE_SHA
    head = RoadHead()
    head.load_state_dict(ckpt['model'])
    head.eval()
    for c in clips:
        tag=c['tag']
        with np.load('/shards/'+tag+'.npz',allow_pickle=False) as z:
            assert z['sha'].item()==c['sha'] and 'labels' not in z
            grid = z['grid']
        prob = torch.cat([head(features(wide,v)).sigmoid() for v in torch.from_numpy(grid).split(48)])
        assert prob.isfinite().all() and len(prob)==c['n']
        with (folder/(tag+'.npy')).open('xb') as f:
            np.save(f,prob.numpy().astype('f2'))
    print('head',ckpt['epoch'],'frames',sum(c['n'] for c in clips))


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    pilot = 'pilot' in sys.argv
    clips = read('/manifest.json')['clips']
    if pilot:
        clips = clips[:2]
    folder = ROOT/('smoke' if pilot else 'evidence')
    folder.mkdir(exist_ok=True)
    if 'road' in sys.argv:
        infer(clips)
    if 'match' in sys.argv:
        with get_context('fork').Pool(2 if pilot else 9) as pool:
            done = list(pool.imap_unordered(process,clips))
        print('feature support, nonzero adjustments',np.array([v[1:] for v in done]).sum(0))
