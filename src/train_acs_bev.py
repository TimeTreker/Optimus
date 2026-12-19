"""Paired, bounded ACS mapping experiment. Does not modify a live trainer."""
import json
from pathlib import Path
import sys
import time
import traceback

import torch

from acs_bev import ACS, inputs
from acs_points import ROOT, WEB, SOURCE, CACHE, SEED, manifest
from metis_joint_data import Clip, Sensors
from town15_fit_cache import atomic_json
from train_metis_joint import optimizer, save_state, train_step, GROUPS


def start(arm,device):
    torch.manual_seed(SEED)
    saved = torch.load(SOURCE/'start.pt',map_location='cpu',weights_only=True)
    if arm=='e7':
        from acs_async import AsyncACS
        net = AsyncACS()
    else:
        net = ACS(arm=='e6')
    missing,extra = net.load_state_dict(saved['model'],strict=False)
    assert set(missing)=={k for k in net.state_dict() if k.startswith('source_map.')} and not extra
    # Restore exactly the four pretrained parameter groups before adding new ones.
    net.to(device)
    sources = net.source_map
    del net.source_map
    opt = optimizer(net)
    opt.load_state_dict(saved['optimizer'])
    net.source_map = sources
    opt.add_param_group(dict(params=[p for p in sources.parameters() if p.requires_grad],
                             lr=5.e-4, base=5.e-4))
    assert {id(p) for p in net.parameters() if p.requires_grad}=={
        id(p) for g in opt.param_groups for p in g['params']}
    assert saved['state']['steps']==54784 and saved['state']['frames']==431838
    memory = saved['memory'].to(device)
    assert memory.shape==(1,5,32,32)
    return net, opt, memory


def fetch(spec,clip,k,device):
    tag,a,b = spec['windows'][k]
    assert tag==clip.e['tag']
    x,y = clip.batch(a,b,device)
    inputs(x,clip,a,b)
    path = CACHE/f'{k:03}.pt'
    deadline = time.monotonic()+1800
    while not path.exists():
        if time.monotonic()>deadline:
            raise TimeoutError(path)
        time.sleep(3)
    target = torch.load(path,map_location='cpu',weights_only=True)
    assert (target['sha'],target['start'],target['end'],target['teacher'])==(
        clip.e['sha'],a,b,spec['sha'])
    assert target['points']==len(x['points'])
    return x,y,target


def pilot():
    spec,train,dev = manifest()
    net,opt,warm = start('e6','cpu')
    sensors = Sensors()
    clip = Clip(train[spec['windows'][0][0]],sensors)
    x,y,teacher = fetch(spec,clip,0,'cpu')
    y['teacher'] = teacher
    opt.zero_grad(set_to_none=True)
    mem,loss,norm = train_step(net,x,y,warm)
    groups = dict(GROUPS, encoder='source_map.points.encode',cl='source_map.points.distill',
                  lidar_pillar='source_map.pillar', write='source_map.reliability',
                  query='source_map.q', sample='source_map.project', read='source_map.emit',
                  fine_gate='detail_fusion.gate')
    stats = {}
    for k,stem in groups.items():
        ps = [p for name,p in net.named_parameters() if name.startswith(stem) and p.grad is not None]
        stats[k] = sum(float(p.grad.square().sum()) for p in ps)**.5
    print('joint',norm,loss,'grad',stats,flush=True)
    for k in ('first','last','cameras','spatial','encoder','cl','lidar_pillar','write','query','sample','read','lanes','links'):
        assert stats[k]>0,k
    before = {k:p.detach().clone() for k,p in net.named_parameters() if p.grad is not None}
    opt.step()
    updated = [k for k,p in net.named_parameters() if k in before and not torch.equal(before[k],p)]
    net.eval()
    with torch.no_grad():
        ctl = net(x,warm)
        sensor = net(dict(x,sd=torch.ones_like(x['sd'])),warm)
        assert torch.equal(sensor['memory'],ctl['memory'])
        assert torch.equal(sensor['direct']['traffic']['lanes']['center'],ctl['direct']['traffic']['lanes']['center'])
        change = {k:v.clone() for k,v in x.items()}
        for key in ('rgb','native','wide','returns','lidar'):
            change[key][-1].zero_()
        change['points'][change['cell']//1024==len(x['step'])-1] = 0
        other = net(change,warm)
        for key in ('center','edges','presence'):
            left,right = [r['fused']['traffic']['lanes'][key] for r in (ctl,other)]
            torch.testing.assert_close(left[:-1],right[:-1],rtol=0,atol=1.e-6)
        assert not torch.equal(left[-1],right[-1])
        # No privileged input in the model. No CL labels on the inference branch.
        assert 'teacher' not in x
        print('pilot verified',len(updated),'updates',flush=True)
        atomic_json(WEB/'pilot.json',dict(params=sum(p.numel() for p in net.parameters() if p.requires_grad),
                    groups=stats,updated=len(updated),losses=loss,sd_independent=True,causal=True,
                    start=spec['sha'],dev=sum(e['end']-e['begin'] for e in dev),locked=6))


def run(device):
    spec,train,dev = manifest()
    assert json.loads((WEB/'pilot.json').read_text())['start']==spec['sha']
    atomic_json(ROOT/'experiment.json',dict(spec,arm=['e4','e6'],cl=.1))
    models = {key:start(key,device) for key in ('e4','e6')}
    for key,p in models['e4'][0].state_dict().items():
        assert torch.equal(p,models['e6'][0].state_dict()[key]),key
    sensors = Sensors()
    path = ROOT/'pair.pt'
    progress = dict(windows=0,frames=0,curve=[],started=time.time())
    if path.exists():
        old = torch.load(path,map_location='cpu',weights_only=True)
        assert old['spec']==spec['sha']
        progress = old['progress']
        for arm,(net,opt,_) in models.items():
            state = old[arm]
            net.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            mem = state['memory']
            models[arm] = net,opt,mem.to(device) if mem is not None else None
        del old
    clip = None
    def publish(phase):
        atomic_json(WEB/'pair.json',dict(progress,device=device,updated=time.time(),phase=phase))
    def save():
        dump = {arm:dict(model=net.state_dict(),optimizer=opt.state_dict(),memory=mem)
                for arm,(net,opt,mem) in models.items()}
        save_state(path,dict(dump,progress=progress,spec=spec['sha']))
    publish('training')
    for k in range(progress['windows'],len(spec['windows'])):
        tag,a,b = spec['windows'][k]
        if clip is None or clip.e['tag']!=tag:
            clip = Clip(train[tag],sensors)
        x,y,target = fetch(spec,clip,k,device)
        result = {}
        for arm,(net,opt,mem) in models.items():
            torch.manual_seed(SEED+spec['start']+k)
            opt.zero_grad(set_to_none=True)
            labels = dict(y,teacher=target) if net.ssl else y
            new,loss,grad = train_step(net,x,labels,mem)
            opt.step()
            models[arm] = net,opt,None if b==clip.size else new
            result[arm] = dict(grad=grad,supervised=sum(v for key,v in loss.items() if key!='cl'),
                               cl=loss.get('cl',0.)*10,graph=loss['graph'])
        progress.update(windows=k+1,frames=progress['frames']+b-a,recording=tag,step=spec['start']+k+1)
        progress['curve'].append(result)
        publish('training')
        if k==0 or (k+1)%16==0 or b==clip.size:
            print(k+1,tag,progress['frames'],result,flush=True)
            save()
        if k in (0,63,127,191):
            save_state(ROOT/'preview.pt',dict(step=progress['step'],
                       models={a:m.state_dict() for a,(m,_,_) in models.items()}))
        if (ROOT/'yield-request').exists():
            save()
            publish('switching')
            raise SystemExit(75)
    assert progress['frames']==2024 and progress['step']==55040
    for arm,(net,_,_) in models.items():
        dest = ROOT/(arm+'.pt')
        if not dest.exists():
            save_state(dest,dict(model=net.state_dict(),state=dict(steps=55040,arm=arm,
                                                                  frames=433862,source=spec['sha'])))
    publish('trained')


if __name__=='__main__':
    torch.set_num_threads(4)
    mode = sys.argv[1]
    try:
        if mode=='pilot':
            pilot()
        else:
            if mode=='pair':
                run(sys.argv[2])
            else:
                from score_acs_bev import evaluate
                evaluate(sys.argv[2])
    except Exception:
        atomic_json(WEB/(mode+'-error.json'),dict(message=traceback.format_exc(),at=time.time()))
        raise
