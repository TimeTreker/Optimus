"""Independent E6 training on every eligible Town15 recording, with a fresh epoch counter."""
from collections import Counter
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
import sys

import torch

from acs_bev import inputs
from acs_full_stream import FullSensors
from acs_points import ROOT, WEB, manifest, teach
from metis_joint_data import Clip, TOTAL
from town15_fit_cache import atomic_json
from train_acs_bev import start
from train_metis_joint import GROUPS, epoch_limit, train_full, train_step


def setup(device,arm='e6'):
    spec,records,dev = manifest()
    train = list(records.values())
    assert len(train)==1811 and len(dev)==43
    assert {e['route'] for e in train}.isdisjoint(e['route'] for e in dev)
    groups = Counter()
    for item in train:
        groups[item['name']] += item['end']-item['begin']
    assert sum(groups.values())==TOTAL
    def signature(items):
        return sha256(json.dumps([(i['tag'],i['sha'],i['begin'],i['end']) for i in items]).encode()).hexdigest()
    config = dict(arm='e6-full',teacher=spec['sha'],originStep=spec['start'],limit=88,
                  train=TOTAL,groups=dict(groups),recordings=len(train),batchesMaxFrames=8,
                  validation=9598,devClips=len(dev),locked=6,trainHash=signature(train),devHash=signature(dev))
    assert arm in ('e6','e7')
    net,opt,_ = start(arm,device)
    loader=FullSensors
    if arm=='e7':
        from acs_replay import ReplaySensors
        from acs_clock import MERGE, WRITE, DEADLINE
        loader=ReplaySensors
        config.update(arm=net.arm,clock=dict(mode='controlled',merge_us=MERGE,write_us=WRITE,
                      deadline_us=DEADLINE),losses=dict(cl=.10,**net.coefficients))
    # Snapshot the original backbone before loading a moving student on resume.
    # Never carry a source recording's recurrent state into a new epoch.
    teacher = deepcopy(net.scene.encoder.image).eval().requires_grad_(False)
    assert not any(p.requires_grad for p in teacher.parameters())
    return config,net,opt,loader(teacher,spec['sha']),train,dev


def pilot():
    assert not (ROOT/'latest.pt').exists()
    cfg,net,opt,sensors,train,dev = setup('cpu')
    groups = dict(GROUPS,points='source_map.points.encode',distill='source_map.points.distill',
                  pillar='source_map.pillar',write='source_map.reliability',query='source_map.q',
                  sample='source_map.project',read='source_map.emit',fine_gate='detail_fusion.gate')
    audit = {}
    before = {k:p.detach().clone() for k,p in net.named_parameters() if p.requires_grad}
    tests = []
    for name in ('scale','expert'):
        entry = next(e for e in train if e['name']==name)
        with closing(sensors.batch_stream([entry],'cpu',4,11)) as stream:
            clip,a,b,x,y,_ = next(stream)
            assert (a,b)==(11,15) and 'teacher' not in x
            standard = Clip(entry,sensors)
            test = inputs(standard.batch(a,b,'cpu')[0],standard,a,b)
            assert x.keys()==test.keys() and all(torch.equal(x[k],test[k]) for k in test)
            target = teach(sensors.teacher,standard,a,b)
            for key in ('index','weight'):
                assert torch.equal(y['teacher'][key],target[key])
            torch.testing.assert_close(y['teacher']['value'],target['value'],atol=.001,rtol=.001)
            assert len(target['index'])>0
            print('matched input + CL',entry['tag'],len(target['index']),flush=True)
            opt.zero_grad(set_to_none=True)
            mem,loss,norm = train_step(net,x,y)
            opt.step()
            assert mem.shape==(1,95,32,32) and torch.isfinite(mem).all()
            assert not any(p.grad is not None for p in sensors.teacher.parameters())
            for key,prefix in groups.items():
                ps = [(k,p) for k,p in net.named_parameters() if k.startswith(prefix) and p.grad is not None]
                grad = sum(float(p.grad.square().sum()) for k,p in ps)**.5
                change = sum(float((p.detach()-before[k]).square().sum()) for k,p in ps)**.5
                if grad>0 and change>0:
                    audit[key] = dict(grad=grad,change=change)
            tests.append(dict(tag=entry['tag'],pairs=len(target['index']),loss=loss,norm=norm))
            print('checked',entry['tag'],norm,'missing',groups.keys()-audit.keys(),flush=True)
    assert audit.keys()==groups.keys()
    with closing(sensors.batch_stream(dev[:1],'cpu',2)) as stream:
        _,_,_,x,y,_ = next(stream)
        assert 'teacher' not in x and 'teacher' not in y
        with torch.inference_mode():
            net.eval()
            out = net(x)
            assert torch.isfinite(out['memory']).all()
            assert torch.isfinite(sum(net.losses(out,x,y).values()))
    result = dict(cfg,groups=audit,trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                  total=sum(p.numel() for p in net.parameters()),tests=tests,dev=9598,isolated=6)
    atomic_json(ROOT/'epoch-limit.json',{'max_epochs':cfg['limit']})
    atomic_json(ROOT/'acs-full.json',cfg)
    atomic_json(WEB/'pilot.json',result)
    atomic_json(WEB/'full-config.json',cfg)
    (ROOT/'prefetch.enabled').touch()
    print('full pilot verified',cfg,flush=True)


def main(device):
    assert device in ('cpu','cuda')
    arm='e7' if (ROOT/'acs-e7.enabled').exists() else 'e6'
    cfg,net,opt,sensors,train,dev = setup(device,arm)
    assert cfg==json.loads((ROOT/'acs-full.json').read_bytes())
    assert 1<=epoch_limit(ROOT)<=cfg['limit']
    print('ACS whole training set',cfg,device,flush=True)
    train_full(net,sensors,train,dev,device,initial_optimizer=opt)


if __name__=='__main__':
    torch.set_num_threads(6)
    if sys.argv[1]=='pilot':
        pilot()
    else:
        main(sys.argv[1])
