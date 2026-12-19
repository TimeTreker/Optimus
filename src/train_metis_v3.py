"""Continue sparse map training from V2 without reading held frames for model selection."""
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from extend_metis_v3 import PARENT, array
from metis_v2 import JointMap
from topology_v5_data import OUT, atomic_json, digest, read
from train_metis_v2 import WEB, gradients, objective, packs

SEED = 21212
LAST_EPOCH = 18


def load_checkpoint(path, sha):
    assert digest(path) == sha
    net = JointMap()
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return net


def save(path, data):
    tmp = path.with_suffix('.partial')
    torch.save(data, tmp)
    tmp.replace(path)


def select(curve):
    return min(curve, key=lambda row: (row['validation'][0], row['epoch']))['epoch']


def validation(net, batches):
    net.eval()
    with torch.no_grad():
        total = sum(objective(net, b, False)[1]*len(b[0]) for b in batches)
    return total/sum(len(b[0]) for b in batches)


def combined(first, second):
    return {k: [a+b for a, b in zip(first[k], second[k], strict=True)] for k in ('normal', 'block')}


def check_sequences(entries):
    previous = array('previous')
    for e in entries:
        start, end = e['begin'], e['end']
        resume = start+50
        # The first four returning frames are rebuilt as cold pairs.
        assert (previous[resume+4:min(resume+16, end)] >= resume).all()
        for tag, begin, stop in [('', start, end), ('-block', start+30, min(start+66, end))]:
            if stop <= begin:
                continue
            with np.load(OUT/'experts'/(str(e['index'])+tag+'.npz')) as r:
                assert np.array_equal(r['ids'], np.arange(begin, stop))
                if tag:
                    off = r['offsets'][min(20, stop-begin)]
                    assert not r['x'][:off, :72].any()
                    assert not r['x'][:off, -4].any()


def train():
    torch.set_num_threads(6)
    random.seed(SEED)
    torch.manual_seed(SEED)
    start = time.monotonic()
    parent = read(PARENT/'trained.json')
    assert parent['selected'] == parent['epochs'] == 8
    old = read(PARENT/'prepared.json')
    extra = read(OUT/'extra.json')
    assert extra['info'] == read(OUT/'expanded.json')['info']
    assert old['meta'] == parent['meta'] and extra['info']['previous'] == parent['sha256']
    entries = read(OUT/'expanded.json')['extra']
    assert [v['index'] for v in extra['routes']] == [v['index'] for v in entries]
    assert all(r['split'] == 1 for r in extra['routes'])
    check_sequences(entries)
    assert not (OUT/'trained.json').exists(), 'training already completed'
    net = load_checkpoint(PARENT/'best.pt', parent['sha256'])
    count = combined(old, extra)
    assert count['normal'][1] > old['normal'][1]
    print('combined', count)
    batches = list(packs(old, PARENT/'features', 1))
    batches.extend(packs(extra, OUT/'experts', 1))
    dev = list(packs(old, PARENT/'features', 2))
    before = validation(net, dev)
    np.testing.assert_allclose(before.numpy(), parent['curve'][-1]['validation'], atol=1e-5)
    cfg = dict(seed=SEED, params=parent['params'], parent=parent['sha256'], start=parent['selected'],
               epochs=LAST_EPOCH, fields=parent['fields'], extra=extra['normal'],
               extra_info=extra['info'], **count)
    history = dict(config=cfg, curve=[], previous=parent['curve'], initial=before.tolist())
    # V2 exported weights only. Use a new optimizer with a smaller restart rate.
    opt = torch.optim.AdamW(net.parameters(), lr=.00055, weight_decay=.001)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, LAST_EPOCH-cfg['start'], eta_min=.00005)
    resume = OUT/'continue.pt'
    if resume.exists():
        record = torch.load(resume, weights_only=True, map_location='cpu')
        assert record['history']['config'] == cfg
        history = record['history']
        net.load_state_dict(record['net'])
        opt.load_state_dict(record['optimizer'])
        lr.load_state_dict(record['lr'])
        torch.set_rng_state(record['rng'])
        random.setstate(record['random'])
        start -= history['curve'][-1]['seconds']
    atomic_json(WEB/'training.json', history)
    for epoch in range(1+cfg['start']+len(history['curve']), LAST_EPOCH+1):
        order = list(range(len(batches)))
        random.shuffle(order)
        net.train()
        total, n = torch.zeros(6), 0
        for j in order:
            batch = batches[j]
            opt.zero_grad(set_to_none=True)
            loss, values = objective(net, batch, True)
            loss.backward()
            if not n and epoch == 9:
                history['gradients'] = gradients(net)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += values*len(batch[0])
            n += len(batch[0])
        assert n == count['normal'][2]+count['block'][2]
        result = validation(net, dev)
        row = dict(epoch=epoch, train=(total/n).tolist(), validation=result.tolist(),
                   lr=lr.get_last_lr()[0], seconds=round(time.monotonic()-start, 2))
        history['curve'].append(row)
        history['selected'] = select(history['curve'])
        lr.step()
        save(OUT/f'epoch-{epoch:02}.pt', net.state_dict())
        save(resume, dict(net=net.state_dict(), optimizer=opt.state_dict(), lr=lr.state_dict(),
                          rng=torch.get_rng_state(), random=random.getstate(), history=history))
        atomic_json(WEB/'training.json', history)
        print('epoch', epoch, 'train', row['train'][0], 'dev', row['validation'][0],
              'elapsed', row['seconds'], 'best', history['selected'])
    chosen = OUT/('epoch-%02d.pt'%history['selected'])
    best = OUT/'best.pt'
    best.write_bytes(chosen.read_bytes())
    assert digest(chosen) == digest(best)
    atomic_json(OUT/'trained.json', dict(sha256=digest(best), **history))


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train()
    else:
        from report_metis_v3 import evaluate, replay, web
        {'evaluate': evaluate, 'replay': replay, 'web': web}[sys.argv[1]]()
