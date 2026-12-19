"""Reproducible, identical-batch fork of one live checkpoint. No changes to its parent."""
import hashlib
import json
import sys

import numpy as np
import torch

import train_metis_joint as base
from train_metis_joint import ROOT, WEB, Joint, SEED, Sensors, splits, atomic_json, optimizer, save_state

EXTRA = dict(high='detail_fusion.high', weights='detail_fusion.gate', adapter='detail_fusion.mix',
             fine_adapter='detail_fusion.fine', shared_adapter='detail_fusion.shared')


def initialize(arm, length):
    assert arm in ('fixed', 'gated', 'protected', 'query','camera','context','guarded') and 0 < length <= 512
    assert not (ROOT/'latest.pt').exists()
    torch.set_num_threads(7)
    torch.manual_seed(SEED)
    sensors = Sensors()
    train, dev = splits()
    parent = ROOT/'start.pt'
    with parent.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    saved = torch.load(parent, map_location='cpu', weights_only=True)
    s = saved['state']
    assert s['frames'] + length*8 < base.TOTAL
    print('start', digest, s['steps'], s['slot'], s['offset'], arm, flush=True)
    def create():
        torch.manual_seed(SEED)
        net = Joint(gated=arm if arm!='fixed' else False)
        missing, extra = net.load_state_dict(saved['model'], strict=False)
        new = ('query_refine.','camera_map.') if arm in ('camera','context','guarded') else 'query_refine.' if arm=='query' else 'detail_fusion.'
        assert not extra and set(missing)=={k for k in net.state_dict() if k.startswith(new)}
        return net
    if arm!='fixed':
        base.GROUPS.update(EXTRA)
    if arm in ('camera','context','guarded'):
        base.GROUPS.update({k:'camera_map.'+k for k in ('query','keys','values','reject','integrate','image','pose')})
    if arm in ('query','camera','context','guarded'):
        assert s['steps']==54784 and length==256
        base.GROUPS.update({name:'query_refine.'+name for name in ('geometry','entry','exit','links') if name!='links'})
        base.GROUPS['edge_refine']='query_refine.links'
    if arm=='guarded':
        base.GROUPS['write_gate']='camera_map.write_gate'
        base.GROUPS['lateral']='camera_map.lateral'
    # Audit on disposable weights. Start from the original state again, including RNG and memory.
    base.pilot(create(), sensors, train, dev)
    net = create()
    opt = optimizer(net)
    if arm!='fixed':
        groups=saved['optimizer']['param_groups']
        groups.extend(opt.state_dict()['param_groups'][len(groups):])
    opt.load_state_dict(saved['optimizer'])
    assert all(int(opt.state[p]['step']) > 0 for n,p in net.named_parameters()
               if p.requires_grad and not n.startswith(('query_refine.','detail_fusion.','camera_map.')))
    # Independently derive the expected shuffled contiguous mini-batches.
    order = np.random.default_rng(SEED+s['epoch']).permutation(len(train))
    windows = []
    for j in range(s['slot'],len(train)):
        e = train[order[j]]
        n = e['end']-e['begin']
        for start in range(s['offset'] if j==s['slot'] else 0, n, 8):
            windows.append([e['tag'], start, min(n,start+8)])
            if len(windows)==length:
                break
        if len(windows)==length:
            break
    assert len(windows)==length
    spec = dict(arm=arm, sha=digest, start=s['steps'], startFrames=s['frames'],
                end=s['steps']+length, windows=windows, epoch=s['epoch'])
    s.update(samples=[],curve=[],preview=s['steps'],arm=arm,origin=s['steps'])
    saved.update(model=net.state_dict(),optimizer=opt.state_dict())
    atomic_json(ROOT/'experiment.json',spec)
    atomic_json(WEB/'fork.json',spec)
    save_state(ROOT/'latest.pt',saved)
    (ROOT/'prefetch.enabled').touch()
    print('ready',spec,flush=True)


def run():
    torch.set_num_threads(8)
    spec = json.loads((ROOT/'experiment.json').read_text())
    assert not (ROOT/'paired.pt').exists()
    torch.manual_seed(SEED)
    sensors = Sensors()
    train,dev = splits()
    net = Joint(gated=spec['arm'] if spec['arm']!='fixed' else False)
    if not (WEB/'junction-before.json').exists():
        net.load_state_dict(torch.load(ROOT/'latest.pt',map_location='cpu',weights_only=True)['model'])
        base.evaluate(net,sensors,dev,'cpu',0)
    base.train_full(net,sensors,train,dev,'cpu',stop_at=spec['end'])


if __name__=='__main__':
    if sys.argv[1]=='pairedrun':
        run()
    else:
        initialize(sys.argv[2], int(sys.argv[3]))
