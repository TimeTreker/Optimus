"""Pilot E7 on both training sources before enabling an independent run."""
from contextlib import closing
import sys

import torch
from acs_points import ROOT, WEB
from train_acs_full import setup
from train_metis_joint import GROUPS, evaluate, train_step
from town15_fit_cache import atomic_json


def pilot():
    assert not (ROOT/'latest.pt').exists()
    cfg,net,opt,sensors,train,dev = setup('cpu','e7')
    groups = dict(GROUPS,points='source_map.points.encode',distill='source_map.points.distill',
                  pillar='source_map.pillar',write='source_map.reliability',query='source_map.q',
                  sample='source_map.project',read='source_map.emit',fine_gate='detail_fusion.gate',
                  delay='source_map.delay',representation='source_map.decoder')
    audit={}
    tests=[]
    for name in ('scale','expert'):
        entry=next(e for e in train if e['name']==name)
        with closing(sensors.batch_stream([entry],'cpu',8,5)) as stream:
            clip,a,b,x,y,_=next(stream)
        assert 'teacher' not in x and not y['teacher']['value'].requires_grad
        print('pilot',entry['tag'],a,b,x['held'],[len(y[k]['index']) for k in ('teacher','mv','mask')],flush=True)
        before={k:p.detach().clone() for k,p in net.named_parameters() if p.requires_grad}
        net.train()
        opt.zero_grad(set_to_none=True)
        mem,loss,norm=train_step(net,x,y)
        opt.step()
        assert mem.shape==(1,95,32,32) and torch.isfinite(mem).all()
        assert not any(p.grad is not None for p in sensors.teacher.parameters())
        for key,prefix in groups.items():
            params=[(k,p) for k,p in net.named_parameters() if k.startswith(prefix) and p.grad is not None]
            grad=sum(float(p.grad.square().sum()) for k,p in params)**.5
            change=sum(float((p.detach()-before[k]).square().sum()) for k,p in params)**.5
            if grad>0 and change>0:
                audit[key]=dict(grad=grad,change=change)
        tests.append(dict(tag=entry['tag'],diagnostics=net.diagnostics,loss=loss,norm=norm))
        print('verified',entry['tag'],net.diagnostics,norm,'missing',groups.keys()-audit.keys(),flush=True)
    assert audit.keys()==groups.keys()
    assert all(any(t['diagnostics'][k]>0 for t in tests) for k in ('mv','mask','temp','cl','delayed'))
    with closing(sensors.batch_stream(dev[:1],'cpu',4)) as stream:
        _,_,_,x,y,_=next(stream)
    assert 'held' not in x and 'teacher' not in x and 'teacher' not in y
    with torch.inference_mode():
        net.eval()
        out=net(x)
        assert torch.isfinite(sum(net.losses(out,x,y).values()))
        # Different future bytes must leave the prediction prefix unchanged.
        modified={**x,'rgb':x['rgb'].clone(),'lidar':x['lidar'].clone(),'wide':x['wide'].clone(),
                  'native':x['native'].clone()}
        j=x['back'][-1,1]
        for k in ('rgb','lidar','wide','native'):
            modified[k][j].zero_()
        other=net(modified)
        for name in ('direct','fused'):
            for k in ('center','presence','edges'):
                torch.testing.assert_close(out[name]['traffic']['lanes'][k][:-1],
                                           other[name]['traffic']['lanes'][k][:-1],rtol=0,atol=1.e-6)
    result=dict(cfg,groups=audit,trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                total=sum(p.numel() for p in net.parameters()),tests=tests,dev=9598,isolated=6)
    atomic_json(ROOT/'epoch-limit.json',{'max_epochs':cfg['limit']})
    atomic_json(ROOT/'acs-full.json',cfg)
    atomic_json(WEB/'pilot.json',result)
    atomic_json(WEB/'full-config.json',cfg)
    (ROOT/'prefetch.enabled').touch()
    (ROOT/'acs-e7.enabled').touch()
    print('E7 pilot passed',len(audit),'groups',flush=True)


def compare():
    cfg,net,opt,sensors,train,dev = setup('cpu','e7')
    ckpt=torch.load(ROOT/'latest.pt',map_location='cpu',weights_only=True)
    step=ckpt['state']['steps']
    net.load_state_dict(ckpt['model'],strict=True)
    results={}
    for mode in ('ideal','sync','async'):
        sensors.mode=mode
        results[mode]=evaluate(net,sensors,dev,'cpu',step,save_preview=False)
        print(mode,step,results[mode]['fused'],flush=True)
    atomic_json(WEB/'clock-sample.json',results)


if __name__=='__main__':
    torch.set_num_threads(5)
    if sys.argv[1]=='e7-pilot':
        pilot()
    elif sys.argv[1]=='e7-compare':
        compare()
