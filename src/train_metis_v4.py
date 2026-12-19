"""Train the V4 adapter on eligible rows. Lock all choices using development data only."""
import random
import sys
import time
import torch
from calibrate_metis_v4 import pack
from metis_map_v4 import LaneRefiner, loss
from prepare_metis_v4 import OUT, WEB, read, digest, atomic_json
from train_metis_v3 import save

EPOCHS = 10
SEED = 21214


def fit():
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    random.seed(SEED)
    init = time.monotonic()
    manifest = read(OUT/'prepared.json')
    assert manifest['audit'] == digest(OUT/'audit.json') and manifest['frames'] == 444863
    assert not (OUT/'trained.json').exists(), 'choose a new output directory'
    net = LaneRefiner()
    train = list(pack(OUT/'features', manifest['rows']))
    val = list(pack(OUT/'features', manifest['rows'], True))
    print('loaded', len(train), len(val), 'batches')
    opt = torch.optim.AdamW(net.parameters(), lr=.0017, weight_decay=.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.00008)
    run = dict(seed=SEED, epochs=EPOCHS, frames=manifest['frames'], rows=manifest['train'],
               params=sum(p.numel() for p in net.parameters()), curve=[], audit=manifest['audit'])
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
        total, n = torch.zeros(3), 0
        for j in order:
            batch = train[j]
            opt.zero_grad(set_to_none=True)
            obj, stats = loss(net, batch)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += stats*len(batch[0])
            n += len(batch[0])
        assert n == run['rows']
        net.eval()
        with torch.no_grad():
            dev = sum(loss(net, b)[1]*len(b[0]) for b in val)/sum(len(b[0]) for b in val)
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
        from report_metis_v4 import select
        select()
