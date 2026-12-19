"""Fit V5 on V4's frozen observations and optimize connected endpoint accuracy."""
import multiprocessing as mp
import sys
import time
import random
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from diagnose_metis_v5 import BASE, foundation
import report_metis_v4 as v4
from prepare_metis_v4 import OUT, WEB, read, digest, atomic_json
from train_metis_v3 import save
import calibrate_metis_v4 as sources
from metis_map_v4 import axes
from metis_map_v5 import encode, frame, relations, JunctionNet, objective

EPOCHS = 10
SEED = 21215
GATE = dict(min_recall=.32, min_stability=.975, min_known_precision=.96, first_second=1,
            nondecreasing=['f1','half','tp','true_edges','stable_rate'], recovery_drop=0.)


def targets(q, pairs, y, known, edge):
    n = len(q)
    idx = np.full(n, -1)
    goal = np.zeros_like(q)
    valid = np.zeros((n, 2), 'f4')
    dist = np.linalg.norm(q[:, None]-y[None], axis=-1).mean(-1)
    i, j = linear_sum_assignment(dist)
    ok = dist[i, j] <= 2.85
    i, j = i[ok], j[ok]
    idx[i] = j
    goal[i] = (y[j]-q[i])@axes(q[i])
    valid[i, 0] = 1.
    valid[i, 1] = edge.any(0)[j] | edge.any(1)[j]
    a, b = idx[pairs].T
    selected = (a >= 0) & (b >= 0)
    truth = np.zeros((len(pairs), 2), 'f4')
    truth[selected, 0] = known[a[selected], b[selected]]
    truth[selected, 1] = edge[a[selected], b[selected]]
    return goal, valid, truth


def samples(job):
    name, folder, record = job
    idx = record['index']
    with np.load(folder/f'{idx}.npz') as r:
        x, q, p, offset, ptr, ids = (r[k] for k in ('x','q','pairs','offsets','ptr','ids'))
    p = p[:, :3].astype('i8')
    enc = encode(x.astype('f4'), q, p)
    batch, n = [], 0
    for j, i in enumerate(ids):
        lines, links, keep, z, score = frame(enc, p, *offset[j:j+2], *ptr[j:j+2])
        if not len(lines):
            continue
        pairs, values = relations(lines, links, score)
        # Read labels only once the complete input graph exists.
        ref = v4.reference(i, name == 'expert')[0]
        target = targets(lines, pairs, *ref)
        batch.append((z, pairs+n, values, *target))
        n += len(z)
    assert len(batch) == record['normal'][1]
    key = name+'-'+str(idx)
    packed = [np.concatenate(parts).astype('i4' if j == 1 else 'f2')
              for j,parts in enumerate(zip(*batch))]
    assert all(np.isfinite(a).all() for a in packed)
    np.savez(dest/(key+'.npz'), *packed)
    return dict(name=key, dev=name=='dev', frames=len(batch), rows=n, pairs=len(packed[1]),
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
    parent = foundation()
    torch.manual_seed(SEED)
    WEB.mkdir(exist_ok=True)
    dest = OUT/('pilot' if pilot else 'features')
    dest.mkdir(exist_ok=True)
    assert not (OUT/'trained.json').exists()
    sources.OUT = BASE
    jobs = sources.tasks(pilot)
    if pilot:
        assert read(OUT/'diagnosis.json')['groups']['auto']['correct'] == 6256
        atomic_json(OUT/'gate.json', dict(parent=parent['sha256'], v4=digest(BASE/'selection.json'),
                                          gate=GATE, seed=SEED, epochs=EPOCHS))
    else:
        assert read(OUT/'pilot.json')['gate'] == digest(OUT/'gate.json')
        assert len(jobs) == 1854
    keys = {r['name']:r['dev'] for r in read(BASE/'prepared.json')['rows']}
    assert all(keys[k+'-'+str(r['index'])] == (k=='dev') for k, _, r in jobs)
    rows = []
    t0 = time.monotonic()
    with mp.get_context('fork').Pool(3 if pilot else 16) as pool:
        for i, item in enumerate(pool.imap(samples, jobs, chunksize=1 if pilot else 3), 1):
            rows.append(item)
            if i % 200 == 0:
                print(i, '/',len(jobs), 'elapsed', round(time.monotonic()-t0, 1))
    counts = {k:sum(r[k] for r in rows if not r['dev']) for k in ('frames','rows','pairs','positives')}
    print(counts)
    if pilot:
        model = JunctionNet()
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
    net = JunctionNet()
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
