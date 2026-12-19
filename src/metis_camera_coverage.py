"""Nominal camera footprint at z=0. Geometric visibility does not imply an observation."""
import base64
from copy import deepcopy
import torch
from bev_policy import CAMERAS, camera_projection, plane
from metis_joint_data import RIG
from score_metis_query import PUB, atomic_json


def support(fov=None):
    rig=deepcopy(RIG)
    if fov is not None:
        for name in CAMERAS:
            rig[name]['attributes']['fov']=fov
    _,mask=camera_projection(rig,256,height_m=0.)
    count=mask.sum(0)
    x,y=plane(256)
    r=torch.hypot(x,y)
    groups=[torch.ones_like(count,dtype=torch.bool),r<8,(r>=8)&(r<16),r>=16]
    def stats(take):
        counts=[int((take&(count==0)).sum()),int((take&(count==1)).sum()),int((take&(count>=2)).sum())]
        assert sum(counts)==int(take.sum())
        return dict(total=sum(counts),bins=counts,share=[n/sum(counts) for n in counts])
    pairs={}
    for i,left in enumerate(CAMERAS):
        for j,right in enumerate(CAMERAS):
            if i<j:
                pairs[left+'-'+right]=int((mask[i]*mask[j]).sum())
    colors=(mask.byte()*(2**torch.arange(4))[:,None,None]).sum(0).byte()
    return dict(fov=[float(rig[c]['attributes']['fov']) for c in CAMERAS],
                names=CAMERAS,stats=[stats(m) for m in groups],pairs=pairs,
                pixels=base64.b64encode(colors.numpy().tobytes()).decode('ascii'))


if __name__=='__main__':
    torch.set_num_threads(1)
    cases=[support(),support(90.),support(80.)]
    for case in cases:
        print(case['fov'],case['stats'][0],case['pairs'])
    atomic_json(PUB/'coverage.json',cases)
