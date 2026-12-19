"""Display-only source traces for sealed Horizon outputs. No scoring or routing."""
from pathlib import Path
import functools
import multiprocessing as mp
import sys
import numpy as np
import torch
from metis_head_fusion import read_map
from metis_v2 import relative
from refit_topology_v11 import align
from sd_local_map import NavigationRoads
from prepare_metis_horizon import ROOT,WEB,CACHE
from train_metis_head_b import OUT,read,digest
from train_metis_horizon import restore
import metis_horizon_map as memory
import evaluate_metis_v2 as storage


@functools.lru_cache(maxsize=1)
def roads():
    return NavigationRoads(Path('/maps/Town15-navigation.osm'))


def centimeters(p):
    return np.rint(p*100).astype(int).tolist()


def prior(poses,anchor,j):
    """Use anchor GNSS and compass only. Hidden samples receive relative odometry."""
    assert anchor<=j
    move=relative(poses[anchor],poses[j])
    # A wide neighborhood covers even a large in-place rotation during blackout.
    margin=(80. if j>anchor else 40.)+float(np.linalg.norm(move[:2]))
    local=roads().local(*poses[anchor,1:4],margin=margin)
    if not local:
        return []
    p=np.asarray([v['points'] for v in local])
    if j>anchor:
        p=align(p,move)
    keep=((p.max(1)>=memory.OUTER_LOW)&(p.min(1)<=memory.OUTER_HIGH)).all(1)
    return centimeters(p[keep])


@torch.inference_mode()
def export(dest,tag,net):
    prefix,n=tag.split('-')
    subset={'path':'held','expert':'fresh','old':'old'}[prefix]
    data=read_map(subset,int(n))
    with np.load(OUT/'predictions'/(tag+'.npz')) as rec:
        poses=rec['pose']
    with np.load(CACHE/f'{subset}-{n}.npz') as d:
        inputs=memory.observe(net,d['grid'],data,poses,spatial=True)
    rows=read(dest/(tag+'.json'))
    result=[dict(frame=v['frame']) for v in rows]
    assert len(result)==len(poses)
    states={}
    saved={}
    for r,(cut,j,anchor) in enumerate(data['counts']):
        row=rows[j]
        state=row if cut==-1 else row['sweep'] if cut==0 else row['blocked'][str(cut)]
        g=state['spatial']
        observed={}
        if anchor==j:
            assert cut==-1 or (cut>0 and j>=cut+20)
            if cut not in states:
                states[cut]=memory.HorizonMap('spatial')
            bank=states[cut].update(inputs[r],trace=observed)
            if cut==-1:
                saved[j]=bank
        else:
            assert r not in inputs and anchor<j
            bank=memory.project(saved[anchor],poses[j])
            assert not observed and (bank.last<=poses[anchor,0]+1.e-5).all()
        # Never infer the association by finding a nearby line in the visualization.
        assert memory.pack_map(bank)==g['bank'],(tag,r,'track replay mismatch')
        ids=set(g['bank']['ids'])
        before={k:centimeters(p) for k,p in observed.items() if k in ids}
        assert set(before)==set(bank.track[(bank.last==bank.pose[0])&(bank.votes>1)])
        start,end=data['offsets'][r:r+2]
        orig=data['origin'][start:end]
        assert len(orig)==len(state['focus']['p'])
        assert g['p'][:len(orig)]==state['focus']['p']
        assert np.allclose(g['age'][:len(orig)],data['ages'][start:end],atol=.00051)
        assert (np.asarray(g['ids'][len(orig):])>=memory.FIRST).all()
        # Core origins are the upstream geometry before the correction stack.
        # They cannot be attributed to wide-map blend weights.
        core={k:line for k,line in enumerate(centimeters(orig)) if line!=g['p'][k] and g['age'][k]<=.001}
        sd=prior(poses,anchor,j)
        key='auto' if cut==-1 else 'sweep' if cut==0 else str(cut)
        result[j][key]=dict(anchor=int(rows[anchor]['frame']),sd=sd,before=before,core=core)
    storage.WEB=dest
    storage.dump_clip(tag+'-layers',result)
    return len(result),len(data['counts'])


def run(tag):
    return export(web,tag,model)


if __name__=='__main__':
    torch.set_num_threads(1)
    mode=sys.argv[1]
    assert mode in ('trial','full','long')
    web=WEB/mode
    folder=ROOT/('fit' if mode=='full' else mode)
    metrics=read(web/'metrics.json')
    choice=metrics['choice']
    assert choice['sha']==digest(folder/'training.json')
    model=restore(folder,choice['epoch'])
    tags=[c['name'] for subset in ('held','fresh','old') for c in metrics[subset]['clips']]
    roads()
    with mp.get_context('fork').Pool(min(5,len(tags))) as pool:
        sizes=list(pool.imap(run,tags))
    print(mode,len(tags),'clips, frames and states',np.sum(sizes,axis=0))
