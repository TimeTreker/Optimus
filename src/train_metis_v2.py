"""CPU joint tuning of temporal projections, map fusion and directed lane heads."""
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from metis_v2 import JointMap, SD
from topology_v5_data import OUT, read, atomic_json, digest

SEED = 21211
EPOCHS = 8
WEB = OUT/'viewer'


def packs(meta, folder, split, size=12288):
    group = []
    count = 0
    for item in meta['routes']:
        if item['split'] != split:
            continue
        for tag, suffix in [('normal', ''), ('block', '-block')]:
            if not item[tag][2]:
                continue
            with np.load(folder/(str(item['index'])+suffix+'.npz')) as r:
                p = r['pairs']
                p[:, :2] += count
                group.append((r['x'].astype('f4'), r['q'], p.astype('i8'), r['label'] >= 0,
                              r['goal'], r['dup']))
                count += len(group[-1][0])
            if count >= size:
                yield tuple(torch.from_numpy(np.concatenate(a)) for a in zip(*group))
                count, group = 0, []
    if group:
        yield tuple(torch.from_numpy(np.concatenate(a)) for a in zip(*group))


def objective(net, batch, training):
    x, q, p, valid, goal, dup = batch
    has = x[:, -4-SD:-4].abs().sum(1) > 0
    # Corrupt only coarse roads that were actually available. Validation uses a fixed mask.
    wrong = has & ((torch.rand(len(x)) < .2) if training else (torch.arange(len(x)) % 5 == 0))
    center, obj, edge, quality = net(x, q, p[:, :3], corrupt=wrong)
    weight = 1. + .45*(1.-x[:, -4]) + .75*x[:, -1]
    force = weight*valid
    delta = center-q
    residual = F.smooth_l1_loss(delta, goal, reduction='none', beta=.35).mean((1, 2))
    d = (delta-goal).norm(dim=-1).mean(-1)
    geo = ((residual+.19*torch.sigmoid((d-.5)/.07)+.10*torch.sigmoid((d-1.)/.08))*force).sum()
    geo = geo/force.sum().clamp_min(1)
    bce = F.binary_cross_entropy_with_logits
    presence = (weight*bce(obj[:, 0], valid.float(), reduction='none')).mean()
    duplicate = (weight*(1.+2.*dup)*bce(obj[:, 1], dup.float(), reduction='none')).mean()
    w = p[:, 3]*weight[p[:, 0]]
    link = (w*bce(edge, p[:, 4].float(), reduction='none')).sum()/w.sum().clamp_min(1)
    road = (bce(quality, (~wrong).float(), reduction='none')*has).sum()/has.sum().clamp_min(1)
    loss = 2.*geo+.40*presence+.18*duplicate+.32*link+.06*road
    return loss, torch.stack([loss, geo, presence, duplicate, link, road]).detach()


def gradients(net):
    keys = ('bev.query', 'bev.key', 'bev.skip', 'memory.track', 'memory.road',
            'decoder.center', 'decoder.objectness', 'decoder.connect')
    norms = {k: sum(float(v.grad.square().sum()) for name, v in net.named_parameters()
                    if name.startswith(k) and v.grad is not None)**.5 for k in keys}
    assert all(np.isfinite(x) and x > 0. for x in norms.values()), norms
    return norms


def fit(smoke):
    torch.set_num_threads(6)
    random.seed(SEED)
    torch.manual_seed(SEED)
    folder = OUT/('pilot-data' if smoke else 'features')
    meta = read(OUT/('pilot.json' if smoke else 'prepared.json'))
    assert meta['meta'] == read(OUT/'audit.json')
    net = JointMap(torch.load(folder/'temporal.pt', map_location='cpu', weights_only=True))
    if smoke:
        mini = next(packs(meta, folder, 1))
        loss, _ = objective(net, mini, True)
        loss.backward()
        results = dict(gradients=gradients(net), loss=loss.item(), lanes=len(mini[0]),
                       params=sum(p.numel() for p in net.parameters()), meta=meta['meta'])
        atomic_json(OUT/'smoke.json', results)
        print(results)
        return
    assert read(OUT/'smoke.json')['meta'] == meta['meta']
    assert meta['normal'][1] >= 300000 and EPOCHS <= 18
    assert not (OUT/'best.pt').exists(), 'use an empty experiment directory'
    start = time.monotonic()
    train = list(packs(meta, folder, 1))
    val = list(packs(meta, folder, 2))
    params = sum(p.numel() for p in net.parameters())
    print('train, val batches', len(train), len(val), 'params', params, 'counts', meta['normal'])
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00015)
    best = float('inf')
    history = dict(seed=SEED, params=params, epochs=EPOCHS, curve=[], normal=meta['normal'],
                   block=meta['block'], fields=['loss', 'geometry', 'presence', 'dup', 'links', 'sd'])
    for epoch in range(1, EPOCHS+1):
        random.shuffle(train)
        net.train()
        total, count = torch.zeros(6), 0
        for batch in train:
            optimizer.zero_grad(set_to_none=True)
            loss, stat = objective(net, batch, True)
            loss.backward()
            if not count and epoch == 1:
                history['gradients'] = gradients(net)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += stat*len(batch[0])
            count += len(batch[0])
        assert count == meta['normal'][2]+meta['block'][2]
        net.eval()
        with torch.no_grad():
            dev = sum(objective(net, b, False)[1]*len(b[0]) for b in val)/sum(len(b[0]) for b in val)
        if dev[0].item() < best:
            best = dev[0].item()
            history['selected'] = epoch
            tmp = OUT/'best.pt.tmp'
            torch.save(net.state_dict(), tmp)
            tmp.replace(OUT/'best.pt')
        row = dict(epoch=epoch, train=(total/count).tolist(), validation=dev.tolist(),
                   lr=schedule.get_last_lr()[0], seconds=round(time.monotonic()-start, 2))
        schedule.step()
        history['curve'].append(row)
        atomic_json(WEB/'training.json', history)
        print(row)
    atomic_json(OUT/'trained.json', dict(meta=meta['meta'], sha256=digest(OUT/'best.pt'), **history))


if __name__ == '__main__':
    if sys.argv[1] == 'evaluate':
        from evaluate_metis_v2 import evaluate
        evaluate()
    else:
        assert sys.argv[1] in ('train', 'smoke')
        fit(sys.argv[1] == 'smoke')
