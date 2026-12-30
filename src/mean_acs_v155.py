"""One fixed, equal checkpoint average. No online interpolation or route branch."""
import torch
from data_acs_v155 import OUT, PREV, WEB, read
from route_acs_v153 import atomic
from acs_v153 import ARCH


def run():
    torch.set_num_threads(4)
    a,b=[torch.load(p,map_location='cpu',weights_only=True)
         for p in [PREV/'model.pt','/source.pt']]
    assert a['arch']==b['arch']==ARCH
    assert a['stats']['release']=='V1.54' and b['stats']['release']=='V1.55'
    assert a['model'].keys()==b['model'].keys()
    changed=[]
    for key,new in b['model'].items():
        old=a['model'][key]
        assert old.dtype==new.dtype and old.shape==new.shape
        if torch.equal(old,new):
            continue
        assert new.is_floating_point()
        mixed=torch.lerp(old.float(),new.float(),.5).to(new.dtype)
        assert torch.isfinite(mixed).all()
        changed.append(key)
        b['model'][key]=mixed
    assert changed
    b['stats'].update(variant='mean',sources=['V1.54','V1.55'],weights=[.5,.5])
    assert not (OUT/'model.pt').exists()
    torch.save(b,OUT/'blend.tmp')
    (OUT/'blend.tmp').replace(OUT/'model.pt')
    atomic(WEB/'mean.json',dict(stats=b['stats'],modified=changed))
    print('equal average',len(changed),b['stats'])


if __name__=='__main__':
    run()
