"""Eight additional epochs, retaining the independent V5 graph checkpoint."""
import sys
import time
import random
import multiprocessing as mp
import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
import calibrate_metis_v4 as sources
import report_metis_v5 as graph
from prepare_metis_v4 import OUT, WEB, read, digest, atomic_json
from train_metis_v3 import save
from decode_metis_v2 import associations
from metis_v2 import relative
from match_metis_v5 import Matcher, describe, pair_features, assign

EPOCHS = 8
TEMPS = (.25, .5, .75, 1., 1.4, 2., 3., 5.)


def prepare_clip(job):
    domain, folder, row = job
    expert = domain == 'expert'
    name = domain+'-'+str(row['index'])
    frames = positives = 0
    pairs = []
    previous = None
    for i, phase, obs in graph.stream(row, expert, training=expert):
        q, adj, z, score, pose = obs
        delta, prob, quality = graph.refine(obs)
        moved = graph.apply_delta(q, delta, graph.plan['gain'])
        now = describe(obs, moved, quality)
        prev = previous is not None and .001 < pose[0]-previous[0][-1][0] <= .35
        if prev:
            old, truth, ids = previous
            a,b,x = pair_features(old,now)
        # Reference data labels the previously generated candidate pair, without entering x.
        y = graph.v4.reference(i, expert)[0][0]
        match = graph.matched(moved,y)
        if prev and len(a):
            u,v = associations(truth,y,relative(old[-1],pose),.5)
            good = (ids[u]>=0) & (match[v]>=0)
            target = np.zeros((len(old[0]),len(q)), 'f4')
            target[ids[u[good]],match[v[good]]] = 1.
            val = target[a,b]
            pairs.append(np.column_stack([x,val]))
            positives += int(val.sum())
        previous = now, y, match
        frames += int(len(q)>0)
    assert frames == row['normal'][1]
    data = np.vstack(pairs).astype('f2') if pairs else np.empty((0,83),'f2')
    assert np.isfinite(data).all()
    np.save(dest/(name+'.npy'), data)
    return dict(name=name, dev=domain=='dev', frames=frames, count=len(data), positives=positives)


def prepare(pilot):
    global dest
    graph.load()
    sources.OUT = graph.BASE
    jobs = sources.tasks(pilot)
    torch.manual_seed(21216)
    dest = OUT/('id-smoke' if pilot else 'id-data')
    dest.mkdir(exist_ok=True)
    if not pilot:
        assert read(OUT/'id-smoke.json')['policy'] == digest(OUT/'selection.json')
        assert len(jobs)==1854
    stats = []
    start = time.monotonic()
    with mp.get_context('fork').Pool(3 if pilot else 18) as pool:
        for i, item in enumerate(pool.imap(prepare_clip,jobs,chunksize=1 if pilot else 2),1):
            stats.append(item)
            if i % 200 == 0:
                print(i,'/',len(jobs),'elapsed', round(time.monotonic()-start,1))
    total = {k:sum(v[k] for v in stats if not v['dev']) for k in ('frames','count','positives')}
    if pilot:
        b = torch.from_numpy(np.load(dest/(stats[0]['name']+'.npy')).astype('f4'))
        model = Matcher()
        loss = binary_cross_entropy_with_logits(model(b[:,:-1]), b[:,-1])
        loss.backward()
        assert torch.isfinite(loss) and model.model[-1].weight.grad.abs().sum()
        print('forward/backward',loss.item())
    else:
        assert total['frames']==444863
    print(total)
    atomic_json(OUT/('id-smoke.json' if pilot else 'id-data.json'),
                dict(policy=digest(OUT/'selection.json'), total=total, records=stats))


def train():
    torch.set_num_threads(5)
    torch.manual_seed(21216)
    random.seed(21216)
    start = time.monotonic()
    manifest = read(OUT/'id-data.json')
    assert manifest['policy'] == digest(OUT/'selection.json')
    assert not (OUT/'match.json').exists()
    def pack(dev):
        pending = []
        for item in manifest['records']:
            if item['dev'] != dev:
                continue
            pending.append(np.load(OUT/'id-data'/(item['name']+'.npy')))
            if len(pending)==6:
                yield torch.tensor(np.vstack(pending),dtype=torch.float32)
                pending=[]
        if pending:
            yield torch.tensor(np.vstack(pending),dtype=torch.float32)
    training, valid = list(pack(False)), list(pack(True))
    model = Matcher()
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00015)
    info = dict(epochs=EPOCHS, seed=21216, policy=manifest['policy'], total=manifest['total'],
                params=sum(p.numel() for p in model.parameters()),curve=[])
    def objective(b):
        return binary_cross_entropy_with_logits(model(b[:,:-1]),b[:,-1])
    for epoch in range(1,EPOCHS+1):
        model.train()
        random.shuffle(training)
        score = 0.
        for batch in training:
            opt.zero_grad(set_to_none=True)
            loss = objective(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            score += loss.item()*len(batch)
        model.eval()
        with torch.no_grad():
            dev = sum(objective(b).item()*len(b) for b in valid)/sum(len(b) for b in valid)
        record = dict(epoch=epoch, train=score/manifest['total']['count'], validation=dev,
                      lr=schedule.get_last_lr()[0], seconds=round(time.monotonic()-start,1))
        info['curve'].append(record)
        info['selected'] = min(info['curve'],key=lambda r:r['validation'])['epoch']
        path = OUT/f'match-{epoch:02}.pt'
        save(path,model.state_dict())
        schedule.step()
        atomic_json(WEB/'matching.json',info)
        print(record)
    chosen = OUT/('match-%02d.pt'%info['selected'])
    info['sha'] = digest(chosen)
    atomic_json(OUT/'match.json',info)


@torch.inference_mode()
def evaluate(entry):
    assert entry['split'] == 2
    stats = np.zeros((len(TEMPS)+1,2),'i8')
    previous = None
    for i,_,obs in graph.stream(entry):
        q, _, _, _, pose = obs
        delta, _, quality = graph.refine(obs)
        moved = graph.apply_delta(q,delta,graph.plan['gain'])
        now = describe(obs,moved,quality)
        y = graph.v4.reference(i)[0][0]
        match = graph.matched(moved,y)
        if previous is not None:
            prior, truth, ids = previous
            motion = relative(prior[-1],pose)
            u,v = associations(truth,y,motion,.5)
            valid = (ids[u] >= 0) & (match[v] >= 0)
            a,b,x = pair_features(prior,now)
            logit = matcher(torch.from_numpy(x)).numpy()
            connections = [associations(prior[0], moved,motion,1.6)]
            connections += [assign(a,b,logit,len(prior[0]),len(q),t) for t in TEMPS]
            for j,(left,right) in enumerate(connections):
                paired = np.full(len(prior[0]),-1)
                paired[left]=right
                stats[j] += [valid.sum(), (paired[ids[u[valid]]]==match[v[valid]]).sum()]
        previous = now, y, match
    return stats


def choose():
    global matcher
    graph.load()
    info = read(OUT/'match.json')
    matcher = graph.read_matcher(info)
    with mp.get_context('fork').Pool(14) as pool:
        result = sum(pool.imap(evaluate,graph.v4.records(2)))
    grid = [dict(temp=t,both=int(n),same=int(s),switches=int(n-s)) for t,(n,s) in zip((0.,)+TEMPS,result)]
    assert grid[0]['switches'] == graph.plan['association'][0]['switches']
    best = min(grid,key=lambda v:v['switches'])
    atomic_json(OUT/'identity.json',dict(grid=grid, temp=best['temp'], match=digest(OUT/'match.json')))
    print('dev',grid)


if __name__ == '__main__':
    if sys.argv[1]=='match':
        train()
    elif sys.argv[1]=='choose':
        choose()
    else:
        prepare(sys.argv[1]=='smoke')
