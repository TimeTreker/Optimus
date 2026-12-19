"""Fit a movement-conditioned residual and link verifier on frozen V5 submaps."""
import multiprocessing as mp
import sys
import time
import random
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from diagnose_metis_v6 import BASE, FIVE, five, load
import report_metis_v4 as v4
from prepare_metis_v4 import OUT, WEB, read, digest, atomic_json
from train_metis_v3 import save
import calibrate_metis_v4 as sources
from metis_map_v4 import axes
from metis_map_v5 import objective
from metis_map_v6 import MapHead, snapshot, features
from train_metis_v5 import targets

EPOCHS = 12
SEED = 21217


def samples(job):
    name, folder, record = job
    idx = record['index']
    expert = name == 'expert'
    bank = five.Evaluation()
    s = None
    batch, n, frames, augmented = [], 0, 0, 0
    poses = five.expert_train_poses if expert else v4.poses
    with np.load(folder/f'{idx}.npz') as data:
        ids = data['ids']
    for j, (i, _, obs) in enumerate(five.stream(record, expert, training=expert)):
        assert ids[j] == i
        s = snapshot(bank, obs, s)
        if not len(s.q):
            continue
        frames += 1
        # One synthetic held observation per four anchors. Never cross a recording boundary.
        step = (3,6,10,15,20,10,12,18)[(j//4+idx)%8]
        times = [i]
        if j%4==idx%4 and j+step<len(ids) and 0 < poses[ids[j+step],0]-s.pose[0] <= 2.1:
            times.append(ids[j+step])
            augmented += 1
        for dest_id in times:
            lines,z,pairs,values = features(s, poses[dest_id])
            target = targets(lines, pairs, *v4.reference(dest_id,expert)[0])
            batch.append((z, pairs+n, values, *target))
            n += len(z)
    assert frames == record['normal'][1]
    key = name+'-'+str(idx)
    packed = [np.concatenate(parts).astype('i4' if j == 1 else 'f2')
              for j,parts in enumerate(zip(*batch))]
    assert all(np.isfinite(a).all() for a in packed)
    np.savez(dest/(key+'.npz'), *packed)
    return dict(name=key, dev=name=='dev', frames=frames, augmented=augmented, rows=n, pairs=len(packed[1]),
                positives=int(packed[-1][:,1].astype('i8').sum()))


def pack(folder, rows, dev, size=22000):
    pending, n = [], 0
    for row in rows:
        if row['dev'] != dev:
            continue
        with np.load(folder/(row['name']+'.npz')) as f:
            items = [f[k].astype('i8' if j == 1 else 'f4') for j, k in enumerate(f.files)]
        items[1] += n
        pending.append(items)
        n += len(items[0])
        if n >= size:
            yield tuple(torch.from_numpy(np.concatenate(col)) for col in zip(*pending))
            pending, n = [], 0
    if n:
        yield tuple(torch.from_numpy(np.concatenate(col)) for col in zip(*pending))


def prepare(pilot):
    global dest
    load()
    torch.manual_seed(SEED)
    WEB.mkdir(exist_ok=True)
    dest = OUT/('pilot' if pilot else 'features')
    dest.mkdir(exist_ok=True)
    assert not (OUT/'trained.json').exists()
    sources.OUT = BASE
    jobs = sources.tasks(pilot)
    if pilot:
        assert len(read(OUT/'diagnosis.json')['windows']) == 173
        atomic_json(OUT/'gate.json', dict(parent=digest(FIVE/'best.pt'), policy=digest(FIVE/'recent.json'),
                                          seed=SEED, epochs=EPOCHS, diagnosis=digest(OUT/'diagnosis.json')))
        (WEB/'index.html').write_bytes(__import__('pathlib').Path('metis_v6_progress.html').read_bytes())
    else:
        assert read(OUT/'pilot.json')['gate'] == digest(OUT/'gate.json')
        assert len(jobs) == 1854
    keys = {r['name']:r['dev'] for r in read(BASE/'prepared.json')['rows']}
    assert all(keys[k+'-'+str(r['index'])] == (k=='dev') for k, _, r in jobs)
    rows = []
    t0 = time.monotonic()
    with mp.get_context('fork').Pool(3 if pilot else 20) as pool:
        for i, item in enumerate(pool.imap(samples, jobs, chunksize=1 if pilot else 3), 1):
            rows.append(item)
            if i % 200 == 0:
                print(i, '/',len(jobs), 'elapsed', round(time.monotonic()-t0, 1))
    counts = {k:sum(r[k] for r in rows if not r['dev']) for k in ('frames','rows','pairs','positives','augmented')}
    print(counts)
    if pilot:
        model = MapHead()
        batch = next(pack(dest, rows, False))
        value, stats = objective(model, batch)
        value.backward()
        assert torch.isfinite(value) and model.output.weight.grad.abs().sum()
        assert model.message[-1].weight.grad.abs().sum()
        print('pilot', stats.tolist())
    else:
        assert counts['frames'] == 444863 and len(rows) == len(keys)
    atomic_json(OUT/('pilot.json' if pilot else 'prepared.json'),
                dict(gate=digest(OUT/'gate.json'), counts=counts, rows=rows))


def fit():
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    random.seed(SEED)
    init = time.monotonic()
    manifest = read(OUT/'prepared.json')
    assert manifest['gate'] == digest(OUT/'gate.json') and manifest['counts']['frames'] == 444863
    assert not (OUT/'trained.json').exists(), 'choose a new output directory'
    net = MapHead()
    train = list(pack(OUT/'features', manifest['rows'], False))
    val = list(pack(OUT/'features', manifest['rows'], True))
    print('loaded', len(train), len(val), 'batches')
    opt = torch.optim.AdamW(net.parameters(), lr=.00145, weight_decay=.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.00008)
    run = dict(seed=SEED, epochs=EPOCHS, frames=manifest['counts']['frames'], rows=manifest['counts']['rows'], pairs=manifest['counts']['pairs'],
               params=sum(p.numel() for p in net.parameters()), curve=[], audit=manifest['gate'])
    resume = OUT/'resume.pt'
    if resume.exists():
        last = torch.load(resume, weights_only=True, map_location='cpu')
        assert last['run']['audit'] == run['audit']
        net.load_state_dict(last['model'])
        opt.load_state_dict(last['optimizer'])
        lr.load_state_dict(last['lr'])
        random.setstate(last['random'])
        torch.set_rng_state(last['rng'])
        run = last['run']
        init -= run['curve'][-1]['seconds']
    atomic_json(WEB/'training.json', run)
    for epoch in range(len(run['curve'])+1, EPOCHS+1):
        net.train()
        order = list(range(len(train)))
        random.shuffle(order)
        total, n = torch.zeros(4), 0
        for j in order:
            batch = train[j]
            opt.zero_grad(set_to_none=True)
            obj, stats = objective(net, batch)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += stats*len(batch[0])
            n += len(batch[0])
        assert n == run['rows']
        net.eval()
        with torch.no_grad():
            dev = sum(objective(net, b)[1]*len(b[0]) for b in val)/sum(len(b[0]) for b in val)
        assert torch.isfinite(dev).all()
        row = dict(epoch=epoch, train=(total/n).tolist(), validation=dev.tolist(), lr=lr.get_last_lr()[0],
                   seconds=round(time.monotonic()-init, 2))
        run['curve'].append(row)
        run['selected'] = min(run['curve'], key=lambda k:k['validation'][0])['epoch']
        lr.step()
        save(OUT/f'epoch-{epoch:02}.pt', net.state_dict())
        save(resume, dict(model=net.state_dict(), run=run, optimizer=opt.state_dict(),
                          lr=lr.state_dict(), rng=torch.get_rng_state(), random=random.getstate()))
        atomic_json(WEB/'training.json', run)
        print('epoch', epoch, 'train', row['train'][0], 'dev', row['validation'][0], 'best', run['selected'],
              'elapsed', row['seconds'])
    chosen = OUT/('epoch-%02d.pt'%run['selected'])
    best = OUT/'best.pt'
    best.write_bytes(chosen.read_bytes())
    assert digest(chosen) == digest(best)
    atomic_json(OUT/'trained.json', dict(sha256=digest(best), **run))


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        fit()
    else:
        prepare(sys.argv[1] == 'pilot')
