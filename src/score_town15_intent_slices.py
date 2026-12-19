"""Slice full trajectories after scoring. Never select inputs using future motion."""
import numpy as np
from acs_native_data import ROOT, read, save

WEB = ROOT/'web/nav-v1'


def main():
    report=read(WEB/'summary.json')
    data=[]
    for clip in report['clips']:
        with np.load(ROOT/'nav-v1'/(clip['tag']+'.npz'),allow_pickle=False) as z:
            assert z['sha']==report['sha'] and len(z['frame'])==clip['n']
            ok=z['active']&z['mask'].all(1)
            y=z['target']
            distance=np.linalg.norm(z['pred'].astype('f8')-y[:,None],axis=-1)
            data.append(np.column_stack([np.arange(len(y)),z['speed'],y[:,-1,1],
                                         distance.mean(2)])[ok])
    x=np.concatenate(data)
    assert len(x)==report['complete']
    np.testing.assert_allclose(x[:,3:].mean(0),[s['ade'] for s in report['scores']])
    masks={'start':x[:,0]<30, 'later':x[:,0]>=30, 'slow':x[:,1]<3,
           'moving':x[:,1]>=3, 'lateral':np.abs(x[:,2])>2}
    groups={}
    for k,mask in masks.items():
        a=x[mask,3:]
        groups[k]=dict(n=len(a),ade=a.mean(0).tolist(),worse=int((a[:,1]>a[:,0]).sum()))
    print(groups)
    save(WEB/'slices.json',dict(sha=report['sha'],groups=groups))


if __name__=='__main__':
    main()
