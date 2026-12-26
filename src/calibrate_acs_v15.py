"""Offline location calibration on group 001 only. No labels in exported features."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import chi2
from acs_v15_priors import (LocationStream, DEG, axes, wrap, read, PACK, ROOT, messages,
                           selected, READ_US, RoadIndex, digest, metric)


def reference(e):
    import carla
    from town15_intent import town
    transform=town().transform_to_geolocation
    rows=[]
    for line in (Path(e['folder'])/'samples.jsonl').read_bytes().splitlines():
        row=json.loads(line)
        p=row['label_pose']
        geo=transform(carla.Location(*p['xyz_m']))
        rows.append([row['frame'],*metric(geo.latitude,geo.longitude),p['yaw_rad']])
    return np.asarray(rows)


def run(fit):
    train,dev,index=selected()
    sd=RoadIndex.read('/roads.json')
    catalog=read('/job/catalog.json')
    assert sd.version==catalog['map']
    errors=[]
    covs=[]
    if not fit:
        cfg=read(ROOT/'calibration.json')
        assert cfg['training']==index['groups'][0]['tags']
        hold=read('/location-manifest.json')
        assert hold['map']==catalog['map'] and hold['locked']==6
        ids={e['tag']:e['sha'] for e in hold['clips']}
    for e in train if fit else dev:
        if not fit:
            assert ids[e['tag']]==e['sha']
        truth=reference(e) if fit else np.asarray(read('/truth/'+e['tag']+'.json'))
        node=LocationStream(sd)
        raw=list(messages(e))
        with np.load(PACK/(e['tag']+'.npz'),allow_pickle=False) as z:
            assert (z['frame']==truth[:,0]).all()
            for i,msg in enumerate(raw):
                packet=node.observe(*msg)
                if packet is None or i==len(raw)-1:
                    continue
                gap=raw[i+1][2]-msg[2]
                if not READ_US<=gap<=150000:
                    continue
                pose=packet['pose']
                assert np.allclose(z['cov'][i],packet['cov'])
                dx=truth[i+1,1:]-truth[i,1:]
                dx[2]=wrap(dx[2])
                ref=truth[i,1:]+dx*(READ_US/gap)
                errors.append(np.r_[axes(pose[2])@(ref[:2]-pose[:2]),wrap(pose[2]-ref[2])])
                covs.append(packet['cov'])
    err=np.asarray(errors)
    cov=np.asarray(covs)
    q=chi2.ppf(.95,2)
    def d2(c):
        return np.einsum('bi,bij,bj->b',err[:,:2],np.linalg.inv(c[:,:2,:2]),err[:,:2])
    if fit:
        # Three globally shared sensor scale factors. Ellipse calibrated jointly.
        sig=np.sqrt(cov.diagonal(axis1=1,axis2=2))
        scale=np.quantile(np.abs(err/sig),.95,axis=0)/1.95996398454
        scale[:2]*=np.sqrt(np.quantile(d2(cov*scale[None,:,None]*scale[None,None,:]),.95)/q)
        assert np.isfinite(scale).all() and (scale>0).all()
        cfg=dict(training=index['groups'][0]['tags'],scale=scale.tolist(),n=len(err),
                 manifest=index['manifest'],code=digest(Path(__file__).read_bytes()))
        with (ROOT/'calibration.json').open('x') as fp:
            json.dump(cfg,fp)
    scale=np.array(cfg['scale'])
    prior=float((d2(cov)<=q).mean())
    cov=cov*scale[None,:,None]*scale[None,None,:]
    sig=np.sqrt(cov.diagonal(axis1=1,axis2=2))
    units=np.array([1.,1.,1./DEG])
    doc=dict(n=len(err),scale=scale.tolist(),rmse=(np.sqrt(np.mean(err**2,0))*units).tolist(),
             sigma=(np.sqrt(np.mean(sig**2,0))*units).tolist(),bias=(err.mean(0)*units).tolist(),
             axis95=(np.abs(err/sig)<=1.95996398454).mean(0).tolist(),
             position95=float((d2(cov)<=q).mean()),uncalibrated95=prior)
    print('train' if fit else 'dev',doc)
    (ROOT/'web'/('calibration-train.json' if fit else 'calibration-dev.json')).write_text(json.dumps(doc))


if __name__=='__main__':
    assert sys.argv[1] in ('fit','check')
    run(sys.argv[1]=='fit')
