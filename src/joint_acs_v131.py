"""Continuation of the native shared perception model used underneath V1.17."""
from pathlib import Path
import torch
from acs_v113 import setup as build,optimizer,RATES,START,SCALE
from acs_staged import WEB,ROOT,save,read,digest

SEED=Path('/v113/groups/group-004.pt')
PRIOR=Path('/v130/web/review/g4')
VERSION='METIS-JOINT-31'
NAMES=['visual','point','writer','fusion','local','road','edge','height','occ','free','divider','depth_value','depth_reliability']

def setup(device,path=SEED):
    # The perception module is loaded strictly, including the existing native decoder.
    net=build('cpu')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    progress=ck['progress']
    if path==SEED:
        assert progress['scheme']=='V1.13' and progress['trained']==40000
    else:
        assert progress['arch']==VERSION and progress['scheme']=='Joint-31'
    net.load_state_dict(ck['model'],strict=True)
    net.net.writer.fast=device=='cuda'
    return net.to(device).train()


def split_check(m,ix,groups):
    assert ix['locked']==m['locked']==6 and len(groups)==4
    used={t for g in groups for t in g['tags']}
    dev={e['tag'] for e in m['dev']}
    old=read(Path('/v117/holdout/lock.json'))['entries']
    new=read(Path('/v130/holdout/lock.json'))['entries']
    held={e['tag'] for e in old+new}
    assert len(used)==163 and len(held)==12 and len(dev)==43
    assert not (held&used or held&dev or dev&used)
    entries=[e for e in m['train'] if e['tag'] in used|held]+m['dev']
    assert len({e['sha'] for e in entries})==218
    assert sum(e['n'] for e in entries if e['tag'] in used)==40000
    for split,tags in [('g4',dev),('validation',{e['tag'] for e in old}),('blind',{e['tag'] for e in new})]:
        assert {c['tag'] for c in read(PRIOR/f'{split}.json')['clips']}==tags
    prior=read(Path('/v117/web/groups-10k.json'))
    assert ix['groups'][:4]==prior['groups'][:4] and ix['seed']==prior['seed']
    return dict(train=163,frames=40000,validation=len(old),blind=len(new),dev=len(dev),isolated=6)


def channels(net):
    return {'divider':net.net.chart.weight.grad[2].float().norm().item(),
        'depth_value':net.net.depth[-1].weight.grad[0].float().norm().item(),
        'depth_reliability':net.net.depth[-1].weight.grad[1].float().norm().item()}
