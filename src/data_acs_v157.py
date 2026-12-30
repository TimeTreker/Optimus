"""METIS V1.57 offline packet sources. All network reads stay local and causal."""
from pathlib import Path
import numpy as np
from acs_native_data import read,ROOT
from acs_v12_labels import Stream
from data_acs_v154 import Capture,burst
from data_acs_v156 import OLD,fresh
from train_acs_v153 import examples

OUT=Path('/out57')
WEB=OUT/'web'
BASE={'v155':Path('/out55/model.pt'),'v156':Path('/out56/model.pt')}
WINDOW=6
VARIANTS=('queue','clear')


def archived(split,name='extra'):
    items={e['sha']:e for e in read(ROOT/'manifest.json')['train']}
    with np.load(OUT/(name+'.npz')) as packets:
        for d in read(OUT/(name+'.json')):
            if d['split']!=split:continue
            e=items[d['sha']]
            assert e['tag']==d['tag'] and e['n']==d['n']
            clip=Stream(e,0,mode='ideal',supervise=False,hold=-1,drop=False)
            key=e['tag']
            road=packets[key]
            for step,tok,frame in zip(clip.steps,road,packets[key+'_frame'],strict=True):
                assert step.frame==frame
                step.road=tok
            clip.span=(d.get('start',0),d.get('end',e['n']))
            yield clip


def legacy(split):
    with np.load(OLD/'packets.npz') as p:
        yield from examples(split,p)


def traffic(split):
    for site in read(OUT/'corridors.json'):
        if site['split']!=split:continue
        for variant in VARIANTS:
            folder=OUT/'rgb'/(site['tag']+'-'+variant)
            obj=read(folder/'record.json')
            if not obj['stats']['valid']:continue
            c=Capture(site,'rgb',variant,root=OUT)
            c.e['tag']='lead-'+c.e['tag']
            c.phases=np.asarray([r['phase'] for r in obj['rows']])
            yield c


def schedule(number):
    """Randomize intact sequences. A carry may only cross adjacent windows."""
    rng=np.random.default_rng(15700+number)
    blocks=[]
    def block(c,i,b):
        assert i>=0 and b<=len(c.steps) and (b-i)%WINDOW==0 and b>i
        assert c.valid[i:b,0].all(),(c.e['tag'],i,b)
        blocks.append([(c,j,j!=i,j+WINDOW!=b) for j in range(i,b,WINDOW)])
    if number==0:
        c=next(archived('train'))
        w=next(archived('train','wait'))
        block(c,0,6)
        block(w,w.span[0],w.span[0]+12)
        return sum(blocks,[])
    for c in archived('train'):
        n=len(c.steps)
        # Disjoint chronological blocks per pass, with a rotating offset.
        if c.e['name']=='expert':
            block(c,n-66,n-6)
        else:
            last=n-31-24
            start=0 if number==1 else int(rng.integers(0,last//2))
            block(c,start,start+24)
        mid=int(rng.integers(n//2,n-31-24))
        block(c,mid,mid+24)
    for c in legacy('train'):
        # Some archived expert clips contain dropped bundles. Pick only
        # uninterrupted context and label support for the regular road block.
        valid=np.flatnonzero(np.convolve(c.valid[:,0].astype(int),np.ones(24),mode='valid')==24)
        i=int(rng.choice(valid))
        block(c,i,i+24)
    if number==1:
        for c in archived('train','wait'):
            block(c,*c.span)
    for c in fresh('train'):
        i=0 if number%2 else int(rng.integers(5,78))
        block(c,i,i+42)
    if number>=2:
        for c in traffic('train'):
            # Keep every available read with a valid short-term label.
            block(c,0,((len(c.steps)-6)//6)*6)
    rng.shuffle(blocks)
    return [v for group in blocks for v in group]
