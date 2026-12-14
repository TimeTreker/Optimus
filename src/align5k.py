"""Register the coarse local road layer, retaining all previous decoders and thresholds."""
import sys,time,multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import sd5k as src
from sd5k import SD,WORK,ROOT,CKPT,read,atomic_json,load_clip,digest,OSM
from map_registration import (MARGIN,XY,EXTENT,WINDOW,RADIUS,AlignmentNet,OffsetFilter,
                              RegisteredMemory,sensor_spectrum,surface,transform,rotation)
from train_fusion5k import save

OUT=Path('/align')
SCENES=['clean','m1','m3','m5','reverse','lateral','stale','broken']
OLD=dict(clean='both',m1='m1',m3='m3',m5='m5',stale='stale',broken='broken')
def request(pose,case,c):
    """Simulation harness only. Always hand the aligner a map, never the offset."""
    offsets={'clean':(0,0),'stale':(0,0),'broken':(0,0),'m1':(.6,.8),'m3':(3*.6,3*.8),
             'm5':(3.,4.),'reverse':(-3.,-4.),'lateral':(4.,-3.)}
    offset=offsets[case]
    roads=src.nav.local(*pose,offset,margin=MARGIN)
    if case in ('stale','broken'):
        # The original stress generator deletes or relinks the visible road graph.
        current=transform(roads,[0.,0.])
        ids={r['id'] for r in current}
        rest=[r for r in roads if r['id'] not in ids]
        if case=='broken':rest=src.corrupt(rest,case,c)
        else:rest=[r for r in rest if (r['id']+c)%4!=0]
        roads=src.corrupt(current,case,c)+rest
    return roads,np.asarray(offset)@rotation(pose[2])

def build_clip(c):
    poses=src.poses(c);raw=load_clip(c)
    rng=np.random.default_rng(4821+c)
    jitter=rng.uniform(-.5,.5,(100,2)).astype('f4')
    training=[];tests=[]
    for j,pose in enumerate(poses):
        spectrum=sensor_spectrum(src.evidence[c*100+j],raw[j][1])
        # A random sub-cell displacement avoids learning to align raster rounding artifacts.
        roads=src.nav.local(*pose,jitter[j]@rotation(pose[2]).T,margin=MARGIN)
        training.append(surface(spectrum,roads))
        test=[]
        for case in SCENES:
            roads,_=request(pose,case,c)
            test.append(surface(spectrum,roads)[:,5:-5,5:-5])
        tests.append(test)
    t=np.array(training,'f4');e=np.array(tests,'f4')
    assert np.isfinite(t).all() and np.isfinite(e).all()
    np.savez(OUT/f'cost-{c:02d}.npz',train=t,jitter=jitter,test=e)
    return float(np.abs(t).max())

def build():
    meta=read(SD/'ready.json');old=read(SD/'report.json')
    assert digest(ROOT/'samples.json')==old['manifest'] and digest(SD/'roads.pt')==old['training']['sha']
    assert digest(CKPT)==meta['meta']['meta']['checkpoint'] and digest(SD/'evidence.npy')==meta['meta']['sha']
    assert digest(OSM)==old['osm'] and digest(WORK/'feedback.pt')==old['history_sha']
    start=time.monotonic()
    with mp.get_context('fork').Pool(10,initializer=src.init) as pool:
        for j,maximum in enumerate(pool.imap_unordered(build_clip,range(50))):
            if j%10==9:print(j+1,round(maximum,2),round(time.monotonic()-start,2),flush=True)
    atomic_json(OUT/'ready.json',dict(manifest=old['manifest'],roads=old['training']['sha'],
                osm=old['osm'],scenes=SCENES,frames=5000))

def test():
    torch.set_num_threads(1)
    # Known x/y sign and scale check using an asymmetric synthetic sensor pattern.
    from scipy.fft import rfft2
    from map_registration import PAD,CHANNELS,SHAPE
    grid=np.zeros((CHANNELS,*SHAPE),'f4')
    grid[0,PAD+24:PAD+29,PAD+32]=1
    roads=[dict(points=[[.25,3.25],[2.25,3.25]],junction=False,id=0,successors=[])]
    a=surface(rfft2(grid),roads)[0]
    loc=np.array(np.unravel_index(a.argmax(),a.shape))-EXTENT
    assert np.array_equal(loc,[4,-3]),loc
    assert AlignmentNet()(torch.zeros((2,CHANNELS,19,19))).shape==(2,13,13)
    m=OffsetFilter()
    assert m.estimate(np.zeros((13,13)),[0.,0,0,0]).confidence==0
    peak=-np.sum((XY-[3,4])**2,axis=-1)
    assert np.linalg.norm(m.estimate(peak,[.1,0,0,0]).shift-[3,4])<.3
    assert m.estimate(None,[.1,0,0,0]).confidence==0 and m.last is None
    assert np.linalg.norm(m.estimate(-np.sum(XY**2,axis=-1),[0,0,0,0]).shift)==0
    print('PASS signs, XY axes, zero peak, empty input, reset')

if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='build':build()
    elif stage=='test':test()
    elif stage=='train':
        from train_align5k import train
        train(int(sys.argv[2]) if len(sys.argv)>2 else 48)
    elif stage=='evaluate':
        from eval_align5k import evaluate
        evaluate()
