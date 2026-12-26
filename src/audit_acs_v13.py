"""Paired diagnosis, no optimization and no changes to the training run."""
import argparse
from pathlib import Path

import numpy as np
import torch

from acs_v12 import Options
from acs_v13 import SpatialPlan
from acs_native_data import digest, read
from cache_acs_v13 import atomic, OUT, grid
from train_acs_v13 import BATCH, FEATURES, SEEDS, load_data


def horizons(diff):
    # S x F x T x XY, then average over seeds and frames (never average predictions).
    mae = np.abs(diff).mean((0,1))
    return dict(x_mae=mae[:,0].tolist(),y_mae=mae[:,1].tolist(),
                y_bias=diff[:,:,:,1].mean((0,1)).tolist(),
                distance=np.linalg.norm(diff,axis=-1).mean((0,1)).tolist())


def paired(diffs, tags, frames, indices):
    # Matched nonparametric bootstrap of entire clips. Average over the same
    # three seeds inside each frame, never count a new seed as a new clip.
    rng = np.random.default_rng(20261220)
    ids = np.unique(indices)
    samples = rng.integers(len(ids),size=(5000,len(ids)))
    sizes = np.bincount(indices)[ids]
    def summarize(delta):
        total = np.bincount(indices,weights=delta)[ids]
        boot = total[samples].sum(1)/sizes[samples].sum(1)
        return dict(delta=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                    improved_clips=int((total<0).sum()),worse_clips=int((total>0).sum()))
    a,b = (diffs[k] for k in ('single_turn','six_turn'))
    off = (np.abs(b[:,:,-1,1])-np.abs(a[:,:,-1,1])).mean(0)
    dd = (np.linalg.norm(b,axis=-1)-np.linalg.norm(a,axis=-1)).mean(0)
    def frame(j):
        return dict(tag=tags[indices[j]],frame=int(frames[j]),delta=float(off[j]),
                    seed_errors={k:d[:,j,-1,1].tolist() for k,d in diffs.items()})
    return dict(absolute_y=summarize(off),half=summarize(dd[:,0]),
                ade=summarize(dd.mean(1)),fde=summarize(dd[:,-1]),
                improvement=frame(off.argmin()),regression=frame(off.argmax()))


@torch.inference_mode()
def sensitivity(source,d,ids,study,diffs,y):
    # One intervention at a time, on exactly the same frozen trained heads.
    # Replacing a channel with zero can be out of distribution. This measures
    # prediction sensitivity, not the performance of a retrained architecture.
    conditions = ['intact','no_imu','no_difference','no_goal','no_bev']
    if source=='native':
        conditions += ['no_environment','zero_feature']
    variants = {c:[] for c in conditions}
    for seed in SEEDS:
        head = SpatialPlan()
        w = torch.load(study/f'six_turn-{seed}.pt',weights_only=True,map_location='cpu')
        assert w['seed']==seed and w['source']==source
        head.load_state_dict(w['model'])
        head.eval()
        for key in variants:
            options = Options(turn=True,difference=key!='no_difference',imu=key!='no_imu',
                              environment=(source=='native' and key!='no_environment'))
            pred = []
            for ix in ids.split(BATCH):
                v,a,env,car,g = [d[k][ix].float() for k in FEATURES]
                if key=='no_goal':
                    g.zero_()
                if key=='no_bev':
                    a[...,5:]=0
                    a[...,:5]=1
                if key=='zero_feature':
                    v.zero_()
                pred.append(head(v,a,grid(),car,g,env,options)[0])
            variants[key].append(torch.cat(pred).numpy().astype('f8')-y)
    errors = np.stack(variants['intact'])
    np.testing.assert_allclose(errors,diffs['six_turn'],atol=4.e-5,rtol=1.e-5)
    result = {}
    for k,items in variants.items():
        e = np.stack(items)
        result[k] = dict(y_bias=float(e[:,:,-1,1].mean()),y_mae=float(abs(e[:,:,-1,1]).mean()),
                         ade=float(np.linalg.norm(e,axis=-1).mean()),
                         change_y=float(abs(e[:,:,-1,1]-errors[:,:,-1,1]).mean()))
        print(k,result[k])
    return result


def audit(source):
    torch.set_num_threads(2)
    study = OUT/('study-'+source)
    target = study/'audit.json'
    if target.exists():
        raise FileExistsError(target)
    stats = read(study/'results.json')
    assert all(digest(Path(k).read_bytes())==v for k,v in stats['code'].items())
    es,d = load_data(source)
    with np.load(study/'trajectories.npz',allow_pickle=False) as z:
        for k in ('frame','cid','expert'):
            assert np.array_equal(z[k],d[k].numpy())
        assert np.array_equal(z['valid'],(d['active'] & d['valid'].all(1)).numpy())
        pid = z['valid'] & ~z['expert']
        y = z['truth'][pid].astype('f8')
        assert np.array_equal(y,d['y'][pid].numpy())
        diffs = {}
        for model in ['cv','ctrv','single_cv','single_turn','six_turn','frozen_e2']:
            keys = [model] if model in z else [f'{model}_{seed}' for seed in SEEDS]
            if keys[0] not in z:
                assert model=='frozen_e2' and source=='lidar'
                continue
            diff = np.stack([z[k][pid] for k in keys]).astype('f8')-y
            for k,e in zip(keys,diff):
                check = stats['metrics'][k]['pid']
                np.testing.assert_allclose([e[:,-1,1].mean(),abs(e[:,-1,1]).mean(),
                    np.linalg.norm(e,axis=-1).mean()],
                    [check['signed_y'],check['abs_y'],check['ade']],atol=1.e-6)
            diffs[model] = diff
        result = dict(frames=len(pid),paired=int(pid.sum()),units='m',
                      horizons={k:horizons(diff) for k,diff in diffs.items()},
                      paired_clips=paired(diffs,[e['tag'] for e in es],z['frame'][pid],z['cid'][pid]))
    print(result['paired_clips'])
    ids = torch.from_numpy(np.flatnonzero(pid))
    result['sensitivity'] = sensitivity(source,d,ids,study,diffs,y)
    atomic(target,result)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source',choices=['lidar','native'],required=True)
    audit(p.parse_args().source)
