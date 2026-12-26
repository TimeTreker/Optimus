"""Shared protocol for perception pretraining and later staged experiments."""
import math
from copy import copy
from pathlib import Path
import time
import torch
from torch import nn
import torch.nn.functional as F

import train_acs_v12 as v12
from acs_native import encode_images
from acs_native_data import ROOT, digest, read, save
from acs_v12_labels import Stream
from acs_v12_loss import train_terms, WEIGHTS
from train_acs_native import amp, magnitude, optimizer

ARCH = (ROOT/'architecture').read_text().strip() if (ROOT/'architecture').exists() else 'ACS-BEV-staged'
assert ARCH in ('ACS-BEV-staged','ACS-BEV-V1.4')
V14 = ARCH=='ACS-BEV-V1.4'


def student():
    from acs_v12 import ACS12
    if V14:
        from acs_v14 import ACS14
        return ACS14()
    return ACS12()

REF = Path('/v12')
WEB = ROOT/'web'
PLAN = {'plan','vehicle'}
PERCEPTION = set(WEIGHTS)-PLAN
# Review the complete E1..4 paired results before opening motion and planning.
ENDS = (4,8,88)


def weights(stage):
    if stage not in (1,2,3):
        raise ValueError('invalid stage')
    w = {k:v for k,v in WEIGHTS.items() if k in PERCEPTION}
    if stage >= 2:
        for k in ('link','dynamic','velocity','future','change'):
            w[k] *= 2
        w['registration'] = .03
    if stage == 3:
        w.update({k:WEIGHTS[k] for k in PLAN if not V14 or k!='vehicle'})
    return w


def protocol():
    m, baseline = v12.config()
    assert sum(e['n'] for e in m['dev']) == 9598
    assert not ({e['sha'] for e in m['train']} & {e['sha'] for e in m['dev']})
    reference = read(REF/'web/pilot.json')
    assert reference['source'] == v12.signature()
    assert reference['manifest'] == baseline['manifest']
    assert reference['seed'] == v12.base.SEED
    assert reference['navigation'] == read(ROOT/'navigation.json')
    return m, reference


class NoTrajectory(nn.Module):
    """Empty adapter for the inherited forward/loss shapes. No learned readout."""
    def forward(self, value, *unused):
        blank = value.new_zeros((len(value),6,2))
        return blank, blank


def sensor_batch(batch, stage):
    raw,aux,target,valid,labels = batch
    if stage == 3:
        return batch
    if V14:
        # Pre-recorded mission in local coordinates is an input in every
        # stage. Expert actions and trajectory targets remain isolated.
        return raw,aux,torch.zeros_like(target),torch.zeros_like(valid),labels
    steps = [copy(f) for f in raw[0]]
    for f in steps:
        f.goal = (0.,)*6
    # Neither expert nor scale waypoints reach the inherited loss routine.
    return (steps,*raw[1:]),aux,torch.zeros_like(target),torch.zeros_like(valid),labels


def setup(device,stage):
    net,teacher,points = v12.setup(device)
    start = torch.load(REF/'start.pt',map_location='cpu',weights_only=True)
    assert start['arch'] == v12.VERSION
    if V14:
        del net
        net = student().to(device).train()
        shared = {k:v for k,v in start['model'].items() if not k.startswith('planner.')}
        # The spatial head now reads the shared representation only.
        shared['spatial.0.weight'] = shared['spatial.0.weight'][:,:net.spatial[0].in_channels]
        missing,extra = net.load_state_dict(shared,strict=False)
        assert not extra and missing and all(k.startswith(('planner.','fusion.')) for k in missing)
    else:
        net.load_state_dict(start['model'],strict=True)
    if stage < 3:
        net.planner = NoTrajectory()
    if stage >= 2:
        from acs_staged_pose import enable
        enable(net,device)
    return net,teacher,points


def measure_conflict(terms,w,out):
    # cosines on shared BEV, before loss scaling by the optimizer
    if 'plan' not in terms:
        return None
    field = out['feature']
    perception = sum(w[k]*v for k,v in terms.items() if k in PERCEPTION)
    if not isinstance(perception,torch.Tensor):
        return None
    a,b = [torch.autograd.grad(x,field,retain_graph=True)[0].float().flatten()
           for x in (terms['plan'],perception)]
    return float(F.cosine_similarity(a,b,dim=0)) if a.norm()>0 and b.norm()>0 else None


def update(models,opt,clip,batch,state,device,stage,audit=False):
    net,teacher,points = models
    raw,aux,y,ok,labels = sensor_batch(batch,stage)
    expert = stage==3 and clip.e['name']=='expert'
    if expert:
        ok=ok.clone()
        for i,f in enumerate(raw[0]):
            if any(k in clip.resets for k in range(f.index-4,f.index+1)):
                ok[i]=False
    burst = len(raw[1])>40 or sum(len(f.writes) for f in raw[0])>46
    if device=='cuda':
        spare=torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()-torch.cuda.memory_allocated()
        burst=burst or spare<27*2**30
    net.visual.set_grad_checkpointing(burst)
    net.writer.checkpoint_writes=burst
    net.writer.fast=device=='cuda'
    opt.zero_grad(set_to_none=True)
    with torch.no_grad(),amp(device):
        dense=encode_images(teacher,aux[0],device)
    w=weights(stage)
    with amp(device):
        if stage==1:
            out=net(raw,state,auxiliary=True)
            reg=None
        else:
            from acs_staged_pose import register
            out,reg=register(net,raw,state)
        terms,counts,_=train_terms(net,out,raw,aux,y,ok,expert,clip.hold,teacher,points,labels,dense)
        if V14:
            terms.pop('vehicle',None)
            counts.pop('vehicle',None)
        if reg is not None:
            terms['registration'],counts['registration']=reg
        assert set(terms)<=set(w)
        if stage<3:
            assert not any(counts.get(k,0) for k in PLAN)
        counts={k:v for k,v in counts.items() if k in w}
        loss=sum(w[k]*v for k,v in terms.items()) if terms else None
    del dense
    result=dict(counts=counts,terms={k:float(v.detach()) for k,v in terms.items()},
                available=int(out['available'].sum()),loss=None)
    if V14:
        from acs_v14 import SOURCES
        n = (out['support']>0).sum(0)
        result['routing'] = dict(sources=list(SOURCES),support=n.tolist(),
                gates=(out['gates'].float().sum(1)/n.clamp_min(1)).tolist())
    if loss is not None:
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite loss')
        if audit and stage==3:
            result['cosine']=measure_conflict(terms,w,out)
        loss.backward()
        result['norm']=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
        if audit:
            result['blocks']=[magnitude(b) for b in net.visual.blocks]
            result['grads']={k:magnitude(getattr(net,k)) for k in v12.MODULES}
            result['grads'].update(link=magnitude(net.lanes.link),motion=magnitude(net.writer.motion))
            if V14:
                result['grads'].update(fusion=magnitude(net.fusion))
                result['layers']=[magnitude(b) for b in net.fusion.blocks]
                result['routers']=[magnitude(b.gate) for b in net.fusion.blocks]
            result['missing']=[k for k,p in net.named_parameters() if p.requires_grad and p.grad is None]
            assert all(p.grad is None for t in (teacher,points) for p in t.parameters())
        opt.step()
        result['loss']=float(loss.detach())
    if device=='cuda':
        torch.cuda.synchronize()
    return out['state'].detach() if out['state'] else None,result


def pilot():
    assert not (ROOT/'latest.pt').exists()
    m,ref=protocol()
    models=setup('cpu',1)
    net=models[0]
    assert not list(net.planner.parameters())
    opt=optimizer(net,'cpu')
    checks=[]
    original=net.visual.blocks[-1].mlp.fc2.weight.detach().clone()
    for name in ('expert-312','scale-0'):
        e=next(j for j in m['train'] if j['tag']==name)
        clip=Stream(e,1,hold=1,drop=True)
        data=clip.window(10,20,True)
        safe=sensor_batch(data,1)
        assert not safe[2].any() and not safe[3].any()
        if V14:
            assert all(a.goal==b.goal for a,b in zip(safe[0][0],data[0][0]))
        else:
            assert all(not any(f.goal) for f in safe[0][0])
        start=time.monotonic()
        state,d=update(models,opt,clip,data,None,'cpu',1,audit=True)
        d.update(tag=name,seconds=time.monotonic()-start)
        print('pilot',d)
        assert state and min(d['blocks'])>0 and d['grads']['planner']==0
        assert not PLAN.intersection(d['terms']) and math.isfinite(d['norm'])
        if V14:
            assert min(d['layers'])>0 and min(d['routers'])>0
        checks.append(d)
    assert not torch.equal(original,net.visual.blocks[-1].mlp.fc2.weight)
    assert set.union(*(set(d['terms']) for d in checks))==PERCEPTION
    assert not set.intersection(*(set(d['missing']) for d in checks))
    assert all(max(d['grads'][k] for d in checks)>0 for k in checks[0]['grads'] if k!='planner')
    spec=dict(arch=ARCH,initial=digest((REF/'start.pt').read_bytes()),manifest=ref['manifest'],
              source=digest(Path(__file__).read_bytes()),seed=ref['seed'],checks=checks,
              params=sum(p.numel() for p in net.parameters()),loss=weights(1),locked=m['locked'],
              train_segments=len(m['train']),dev_segments=len(m['dev']),ends=ENDS)
    if V14:
        spec['fusion_source']=digest(Path('acs_v14.py').read_bytes())
    save(WEB/'pilot.json',spec)
    print('PASS',sorted(PERCEPTION),spec['params'])


if __name__=='__main__':
    pilot()
