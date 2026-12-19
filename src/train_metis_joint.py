"""Joint training from camera and point cloud sequences. See METIS_JOINT.md."""
import os
import sys
import json
import time
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from metis_joint import Joint
from metis_joint_data import Clip, Sensors, splits, CAMERAS, TOTAL
from score_metis_v2 import measure, report
from town15_fit_cache import atomic_json

ROOT = Path('/joint')
WEB = ROOT/'viewer'
EPOCHS = 500
SEED = 21233
GROUPS = dict(
    patch='scene.encoder.image.backbone.patch_embed',
    first='scene.encoder.image.backbone.blocks.0.',
    last='scene.encoder.image.backbone.blocks.11.',
    cameras='scene.encoder.camera_lift.view_attention',
    lidar='scene.encoder.camera_lift.lidar_query',
    lift='scene.encoder.camera_lift.attention',
    spatial='scene.encoder.fuse', temporal='scene.encoder.history_match',
    native='native', hint='hint', wide='wide.stem', wide_score='wide.dense', wide_shape='wide.decoder',
    memory='retain', map='map.gates', map_read='map.project', shared='scene.traffic.fusion',
    vectors='scene.traffic.vector', lanes='scene.traffic.graph.geometry',
    confidence='scene.traffic.graph.existence', links='scene.traffic.graph.edge_start',
    topology='scene.traffic.raster', space='scene.space.', fine='scene.fine',
    occupancy='scene.occupancy', forecast='scene.forecast', divider='scene.virtual_divider')


def optimizer(net):
    blocks = [[], [], []]
    for name, param in net.named_parameters():
        if param.requires_grad and not name.startswith(('detail_fusion.', 'query_refine.', 'camera_map.')):
            i = 0 if name.startswith('scene.encoder.image.backbone.') else 1 if name.startswith('scene.') else 2
            blocks[i].append(param)
    opt = torch.optim.AdamW([dict(params=p, lr=lr, base=lr)
                              for p, lr in zip(blocks, (1e-6, 6e-6, 3e-5))], weight_decay=.01)
    if getattr(net, "detail_fusion", None) is not None:
        opt.add_param_group(dict(params=net.detail_fusion.parameters(), lr=3e-4, base=3e-4))
    if getattr(net,'query_refine',None) is not None:
        opt.add_param_group(dict(params=net.query_refine.parameters(), lr=6e-4, base=6e-4))
    if getattr(net,'camera_map',None) is not None:
        opt.add_param_group(dict(params=net.camera_map.parameters(), lr=8e-4, base=8e-4))
    return opt


def train_step(net, x, y, memory=None, timer=None):
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x['rgb'].is_cuda):
        out = net(x, memory)
    if timer:
        timer.mark('forward')
    losses = net.losses(out, x, y)
    if timer:
        timer.mark('loss')
    sum(losses.values()).backward()
    if timer:
        timer.mark('backward')
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 4., error_if_nonfinite=True)
    return out['memory'].detach(), {k: float(v.detach()) for k, v in losses.items()}, float(norm)


def pilot(net, sensors, train, dev):
    opt = optimizer(net)
    audit = {}
    before = {k: v.detach().clone() for k, v in net.named_parameters() if v.requires_grad}
    checks = []
    for e in [next(v for v in train if v['name'] == name) for name in ('scale', 'expert')]:
        clip = Clip(e, sensors)
        x, y = clip.batch(11, 15, 'cpu')
        net.train()
        opt.zero_grad(set_to_none=True)
        _, losses, norm = train_step(net, x, y)
        opt.step()
        for name, prefix in GROUPS.items():
            layer = [(k, p) for k, p in net.named_parameters() if k.startswith(prefix) and p.grad is not None]
            grad = sum(p.grad.square().sum().item() for k, p in layer)**.5
            delta = sum((p.detach()-before[k]).square().sum().item() for k, p in layer)**.5
            if grad > 0 and delta > 0:
                audit[name] = dict(grad=grad, change=delta)
        checks.append(dict(clip=e['tag'], loss=losses, norm=norm))
        print(e['tag'], losses, 'missing', sorted(GROUPS.keys()-audit.keys()), flush=True)
    missing = [k for k, p in net.named_parameters() if p.requires_grad and p.grad is None]
    print('unused', missing[:25])
    assert not missing and len(audit) == len(GROUPS)
    net.eval()
    with torch.no_grad():
        ctl = net(x)
        alt = net(dict(x, sd=torch.ones_like(x['sd'])))
        assert torch.equal(ctl['direct']['traffic']['lanes']['center'], alt['direct']['traffic']['lanes']['center'])
        assert torch.equal(ctl['memory'], alt['memory'])
        change = {k: v.clone() for k, v in x.items()}
        for k in ('rgb', 'native', 'wide', 'lidar', 'returns'):
            change[k][-1].zero_()
        other = net(change)
        assert torch.equal(ctl['fused']['traffic']['lanes']['center'][:-1],
                           other['fused']['traffic']['lanes']['center'][:-1])
        assert not torch.equal(ctl['fused']['traffic']['lanes']['center'][-1],
                               other['fused']['traffic']['lanes']['center'][-1])
    result = dict(trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                  total=sum(p.numel() for p in net.parameters()), groups=audit, tests=checks,
                  disconnected=missing, causal=True, train=TOTAL, dev=9598, isolated=6)
    atomic_json(WEB/'pilot.json', result)
    print('verified', result['trainable'], len(audit))


def graph_stats(graph, truth):
    lanes = graph['lanes']
    ids = np.array([v['id'] for v in lanes], 'i8')
    q = np.array([v['center'] for v in lanes], 'f4').reshape(-1, 12, 2)
    adj = np.zeros((len(q), len(q)), bool)
    index = {v: i for i, v in enumerate(ids)}
    for v in graph['successors']:
        adj[index[v['from']], index[v['to']]] = True
    counts, _ = measure(q, adj, ids, *truth)
    return counts


def wide_display(net, out):
    from metis_horizon_map import local_peaks, suppress
    scores = out['wide'].float().sigmoid().cpu()
    keys = local_peaks(scores)
    q, qual = net.wide.vectors(tuple(v.float() for v in out['wide_features']),
                               keys.clamp_min(0).flatten().to(out['wide'].device))
    prob = scores.flatten()[keys] * (.64+.36*qual.cpu().view_as(keys).sigmoid())
    result = []
    for v, s, key in zip(q.cpu().numpy().reshape(len(keys), -1, 7, 2), prob.numpy(), keys.numpy()):
        join = key % 12 < 8
        ok = (key >= 0) & (s >= np.where(join, .105, .16))
        ok &= ((v[:, 3] >= (-32, -32)) & (v[:, 3] < (55, 32))).all(-1)
        ix = np.flatnonzero(ok)
        ix = ix[suppress(v[ix], join[ix], s[ix])]
        result.append([dict(p=np.round(v[i].astype('f8'), 2).tolist(), join=bool(join[i]), s=round(float(s[i]), 3)) for i in ix])
    return result


def compact(graph):
    return dict(lanes=[dict(id=v['id'], p=np.round(v['center'], 2).tolist(), s=round(v['confidence'], 3))
                       for v in graph['lanes']],
                edges=[[v['from'], v['to']] for v in graph['successors']])


def prediction_frames(net, clip, start, out, x, records):
    """Shared output decoder for training previews and label-free replay."""
    ref = []
    vectors = net.scene.traffic.vector.decode(out['direct']['traffic']['vectors'], net.cuts)
    grid = out['direct']['space'].argmax(1).cpu().numpy()
    occupancy = out['direct']['occupancy'].argmax(1).cpu().numpy()
    surface = out['direct']['surface'].float().cpu().numpy()
    future = out['direct']['future_1s'].sigmoid().cpu().numpy()
    divider = out['direct']['virtual_divider'].sigmoid().cpu().numpy()
    history = out['history'][:, 0].float().cpu().numpy()
    roads = x['sd'][:, 0].float().cpu().numpy()
    wide = wide_display(net, out)
    for i, row in enumerate(records):
        k = start+i
        r = clip.rows[k]
        tag = clip.e['tag']+'-'+str(r['frame'])
        def cells(mask):
            return np.flatnonzero(mask).tolist()
        timing={}
        if 'plan' in x:
            _,d,batches=x['plan'][i]
            base=round(r['sim_time_s']*1e6)
            timing['events']=dict(read=d-base,versions=[dict(cutoff=u-base,pub=p-base,
                arrivals=[[m,d-u+t] for m,t,_ in rows]) for u,p,rows in batches])
        ref.append(dict(tag=tag, frame=r['frame'], **timing, lanes=compact(row[0]), fused=compact(row[1]),
                        vectors=[dict(v, points=np.round(v['points'], 2).tolist()) for v in vectors[i]], history=cells(history[i]>.08), sd=cells(roads[i]>.05),
                        occupied=cells(grid[i] == 2), free=cells(grid[i] == 1), future=cells(future[i]>.5),
                        occupancy=cells(occupancy[i] == 2), outside=cells(grid[i] == 3),
                        surface=cells(surface[i] >= 0),
                        divider=cells(divider[i]>.5), wide=wide[i]))
    return ref


def preview(net, clip, start, out, x, records, counts, ref):
    for i, frame in enumerate(prediction_frames(net, clip, start, out, x, records)):
        r = clip.rows[start+i]
        tag = frame['tag']
        for cam in CAMERAS:
            name = WEB/(tag+'-'+cam+'.jpg')
            if not name.exists():
                shutil.copyfile(clip.folder/r['files'][cam], name)
        ref.append(dict(frame, scores=counts[i]))


def batch_stream(entries, sensors, device, size, offset=0, *, single_sample=False):
    """Set /joint/prefetch.enabled to opt into host-side pipelining for this run only."""
    if hasattr(sensors,'batch_stream'):
        yield from sensors.batch_stream(entries,device,size,offset,single_sample=single_sample)
        return
    if (ROOT/'prefetch.enabled').is_file():
        from metis_joint_stream import Prefetch, StreamClip
        with Prefetch(sensors, device, ROOT/'sensor-blobs-v1', workers=5, depth=8) as stream:
            if single_sample:
                clip = StreamClip(entries[0], sensors, stream.pool, stream.cache)
                mid = clip.size//2
                sequence = stream.batches(clip, mid-16, mid+16, size)
            else:
                sequence = stream.sequence(entries, size, offset)
            yield from stream.read(sequence)
    else:
        for i, e in enumerate(entries):
            clip = Clip(e, sensors)
            begin, finish = (clip.size//2-16, clip.size//2+16) if single_sample else (offset if i == 0 else 0, clip.size)
            for start in range(begin, finish, size):
                end = min(start+size, finish)
                t = time.perf_counter()
                x, y = clip.batch(start, end, device)
                yield clip, start, end, x, y, time.perf_counter()-t


class Throughput:
    def __init__(self, device):
        self.device = device
        self.samples = []
        self.trace = []
        self.last = time.perf_counter()

    def mark(self, name):
        if self.device == 'cuda':
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.trace.append((name, event))
        else:
            self.trace.append((name, time.perf_counter()))

    def record(self, step, frames, wait, started):
        now = time.perf_counter()
        row = dict(step=step, frames=frames, queue_wait=wait, update=now-started, loader=started-self.last)
        if self.trace:
            if self.device == 'cuda':
                self.trace[-1][1].synchronize()
            for (_, a), (name, b) in zip(self.trace, self.trace[1:]):
                row[name] = (a.elapsed_time(b)*.001 if self.device == 'cuda' else b-a)
            self.trace.clear()
        self.samples = (self.samples+[row])[-128:]
        if step % 32 == 0 or len(self.samples) == 4:
            span = sum(s['loader']+s['update'] for s in self.samples)
            output = dict(device=self.device, step=step, n=len(self.samples), time=time.time(),
                          prefetch=(ROOT/'prefetch.enabled').exists(),
                          fps=sum(s['frames'] for s in self.samples)/max(span, .001))
            for k in ('queue_wait', 'update', 'loader', 'forward', 'loss', 'backward', 'optimizer'):
                v = [s[k] for s in self.samples if k in s]
                if v:
                    output[k+'_ms'] = round(1000*sum(v)/len(v), 2)
            atomic_json(WEB/'throughput.json', output)
            with (ROOT/'throughput.jsonl').open('a') as f:
                print(json.dumps(output), file=f)
        self.last = time.perf_counter()


@torch.no_grad()
def evaluate(net, sensors, dev, device, step, full=False, *, save_preview=True):
    from bev_policy import relative_pose
    from refit_topology_v11 import align
    net.eval()
    dec = net.scene.traffic.graph
    totals = [Counter(), Counter(), Counter()]
    loss, seen, ref = 0., 0, []
    entries = dev if full else [next(e for e in dev if e['tag'] == 'dev-308')]
    stream = batch_stream(entries, sensors, device, 8, single_sample=not full)
    last = None
    for clip, start, end, x, y, _ in stream:
        if clip is not last or start in getattr(clip, 'reset', ()):
            last, memory, saved = clip, None, []
        out = net(x, memory)
        memory = out['memory']
        loss += float(sum(net.losses(out, x, y).values()))*(end-start)
        seen += end-start
        graphs = [{k: v.float().cpu() for k, v in out[a]['traffic']['lanes'].items() if k != 'tokens'}
                  for a in ('direct', 'fused')]
        labels, links, n = (y[k].cpu().numpy() for k in ('lane_geometry', 'lane_links', 'lane_count'))
        records, counts = [], []
        for i, j in enumerate(range(start, end)):
            truth = (labels[i, :n[i], 0].astype('f4'), *links[i, :, :n[i], :n[i]])
            row = [dec.decode(g, i) for g in graphs]
            values = [graph_stats(g, truth) for g in row]
            records.append(row)
            counts.append(values)
            for counter, value in zip(totals, values):
                counter.update(value)
            # Independent one-second probes, using only the saved anchor and relative odometry.
            # Never write observations from inside the gap to this counterfactual branch.
            stamp = clip.rows[j]['sim_time_s']
            saved.append((stamp, j, row[1]))
            while saved and stamp-saved[0][0] >= .975:
                previous, anchor, old = saved.pop(0)
                if stamp-previous <= 1.025:
                    motion = relative_pose(clip.rows[anchor], clip.rows[j])
                    lanes = [dict(v, center=align(np.array(v['center']), motion)) for v in old['lanes']]
                    totals[2].update(graph_stats(dict(old, lanes=lanes), truth))
        if not full and save_preview:
            preview(net, clip, start, out, x, records, counts, ref)
        if (ROOT/'yield-request').exists():
            return None
    assert seen == (9598 if full else 32)
    result = dict(tag='dev-308' if not full else 'dev', step=step, n=seen, loss=loss/seen, direct=report(totals[0]), fused=report(totals[1]),
                  projected=report(totals[2]), updated=time.time())
    if not full and save_preview:
        atomic_json(WEB/('junction-before.json' if step == 0 else 'junction.json'), dict(result, frames=ref))
    net.train()
    return result


def save_state(file, value):
    tmp = file.with_suffix('.part')
    torch.save(value, tmp)
    tmp.replace(file)


def epoch_limit(root):
    """Absolute experiment ceiling including completed epochs, also on device migration."""
    settings = root/'epoch-limit.json'
    if not settings.is_file():
        return EPOCHS
    limit = json.loads(settings.read_text())['max_epochs']
    if type(limit) is not int or not 1 <= limit <= EPOCHS:
        raise ValueError(f'expected an integer max_epochs between 1 and {EPOCHS}')
    return limit


def train_full(net, sensors, train, dev, device, *, stop_at=None, initial_optimizer=None):
    import math
    assert device in ('cpu', 'cuda') and (WEB/'pilot.json').exists()
    if device == 'cuda':
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    limit = epoch_limit(ROOT)
    print('epoch ceiling',limit,flush=True)
    net.to(device)
    opt = initial_optimizer if initial_optimizer is not None else optimizer(net)
    latest = ROOT/'latest.pt'
    request = ROOT/'yield-request'
    state = dict(epoch=1, slot=0, offset=0, frames=0, steps=0, stale=0, best=None, best_score=None,
                 history=[], curve=[], started=time.time(), preview=-1, elapsed=0., completed=0)
    memory = None
    if initial_optimizer is not None:
        state.update(arm=getattr(net,'arm','e6-full'), origin=54784)
    if latest.exists() and net.query_refine is None and not (WEB/'junction-before.json').exists():
        # Regenerate the same initialization for a new fixed review clip, without changing the optimizer.
        if evaluate(net, sensors, dev, device, 0) is None:
            raise SystemExit(75)
    if latest.exists():
        checkpoint = torch.load(latest, map_location='cpu', weights_only=True)
        net.load_state_dict(checkpoint['model'])
        opt.load_state_dict(checkpoint['optimizer'])
        state = checkpoint['state']
        torch.set_rng_state(checkpoint['rng'])
        memory = checkpoint['memory']
        if memory is not None:
            memory = memory.to(device)
        if device == 'cuda' and checkpoint.get('cuda') is not None:
            torch.cuda.set_rng_state(checkpoint['cuda'])
        del checkpoint
        print('resume', state['epoch'], state['slot'], state['offset'], state['steps'])
    if (ROOT/'paired.enabled').is_file() and state['completed'] < limit and state['stale'] < 8:
        from profile_joint_input import compare
        live_note = dict(state, phase='profile', device=device, limit=limit, total=TOTAL, updated=time.time(), speed=0.)
        atomic_json(WEB/'live.json', live_note)
        compare(net, sensors, train[0], device, ROOT, train_step, optimizer)
    if state.get('arm') in ('query','camera','context','guarded'):
        target = json.loads((ROOT/'experiment.json').read_text())['end']
        if state['steps'] < target:
            stop_at=target
        elif state['steps']==target and not (ROOT/(state['arm']+'.pt')).exists():
            save_state(ROOT/(state['arm']+'.pt'), dict(model=net.state_dict(),state=state))
        if state['steps']>=target and state.get('arm')=='camera' and (ROOT/'freeze-at-target').exists():
            return
    if stop_at is not None:
        spec = json.loads((ROOT/'experiment.json').read_text())
        assert state['steps'] < stop_at == spec['end']
    size = 8
    begin = time.monotonic()
    prior_time = state['elapsed']
    initial_count = state['completed']*TOTAL+state['frames']

    def live(phase):
        elapsed = time.monotonic()-begin
        state['elapsed'] = prior_time+elapsed
        count = state['completed']*TOTAL+state['frames']-initial_count
        atomic_json(WEB/'live.json', dict(state, phase=phase, device=device, limit=limit, total=TOTAL,
                                          updated=time.time(), speed=count/max(elapsed, .001)))

    def checkpoint_now():
        save_state(latest, dict(model=net.state_dict(), optimizer=opt.state_dict(), state=state,
                                memory=memory, rng=torch.get_rng_state(),
                                cuda=torch.cuda.get_rng_state() if device == 'cuda' else None))

    def switch():
        live('switch')
        checkpoint_now()
        raise SystemExit(75)

    def sample():
        live('sample')
        result = evaluate(net, sensors, dev, device, state['steps'])
        if result is None:
            switch()
        state['preview'] = state['steps']
        state['samples'] = ([r for r in state.get('samples', []) if r.get('tag') == 'dev-308']+[result])[-60:]
        print('sample', result['step'], result['n'], result['fused']['f1'])

    ready = WEB/'junction.json'
    missing_projection = (not ready.exists() or
                          'occupancy' not in json.loads(ready.read_bytes())['frames'][0])
    if state['preview'] < 0 or (state['steps'] > 0 and missing_projection):
        sample()
        checkpoint_now()
    while state['epoch'] <= limit and state['stale'] < 8:
        epoch = state['epoch']
        order = np.random.default_rng(SEED+epoch).permutation(len(train))
        # A checkpoint may have been requested after a clip's final optimizer update.
        if state['slot'] < len(order):
            pending = train[order[state['slot']]]
            if state['offset'] == pending['end']-pending['begin']:
                state['slot'] += 1
                state['offset'] = 0
                memory = None
        entries = [train[i] for i in order[state['slot']:]]
        net.train()
        meter = Throughput(device)
        for clip, start, end, x, y, wait in batch_stream(entries, sensors, device, size, state['offset']):
            if request.exists():
                switch()
            started = time.perf_counter()
            e = clip.e
            assert e['tag'] == train[order[state['slot']]]['tag'] and state['offset'] == start
            if stop_at is not None:
                assert spec['windows'][state['steps']-spec['start']] == [e['tag'],start,end]
            state['clip'] = e['tag']
            timer = meter if state['steps'] % 16 == 0 or not meter.samples else None
            if timer:
                timer.mark('begin')
            # Warm up, then reduce the rates if consecutive full validations plateau.
            warm = min(1., .1+.9*(state['steps']+1)/600)
            for group in opt.param_groups:
                group['lr'] = group['base']*warm*.5**(state['stale']//3)
            opt.zero_grad(set_to_none=True)
            if start in getattr(clip, 'reset', ()):
                memory = None
            memory, losses, norm = train_step(net, x, y, memory, timer)
            opt.step()
            state['steps'] += 1
            state['offset'] = end
            state['frames'] += end-start
            step = state['steps']
            if timer:
                timer.mark('optimizer')
            meter.record(step, end-start, wait, started)
            state.update(losses=losses, norm=norm, lr=[g['lr'] for g in opt.param_groups])
            state['curve'] = (state['curve']+[[step, sum(losses.values())]])[-200:]
            if end == clip.size:
                memory = None
                state['slot'] += 1
                state['offset'] = 0
            if initial_optimizer is not None:
                state['teacher_points'] = state.get('teacher_points',0)+len(y['teacher']['index'])
                if hasattr(net,'diagnostics'):
                    diag=net.diagnostics
                    state['events']=diag
                    total=state.setdefault('event_counts',{})
                    for k,v in diag.items():
                        if k!='spread':
                            total[k]=total.get(k,0)+v
                            if k in ('mv','mask','temp','cl') and not v:
                                total[k+'_empty']=total.get(k+'_empty',0)+1
            if step <= 4 or step % 4 == 0 or end == clip.size or (initial_optimizer is not None and device=='cpu'):
                live('train')
            if step <= 4 or step % 128 == 0:
                print(epoch, state['frames'], step, e['tag'], sum(losses.values()), norm, flush=True)
            if request.exists():
                switch()
            if step == stop_at:
                sample()
                if state.get('arm') in ('query','camera','context','guarded'):
                    live('train')
                    checkpoint_now()
                    save_state(ROOT/(state['arm']+'.pt'),dict(model=net.state_dict(),state=state))
                    if state.get('arm')=='camera' and (ROOT/'freeze-at-target').exists():
                        live('paired')
                        return
                    stop_at=None
                else:
                    live('paired')
                    checkpoint_now()
                    save_state(ROOT/'paired.pt', dict(model=net.state_dict(), state=state))
                    return
            elif step in (1, 64) or step % 256 == 0:
                sample()
                live('train')
                checkpoint_now()
            elif step % 128 == 0 or (initial_optimizer is not None and step % 16 == 0 and device=='cpu'):
                checkpoint_now()
            # Exclude checkpoint serialization and validation from step timings only.
            meter.last = time.perf_counter()
        assert state['frames'] == TOTAL
        live('dev')
        checkpoint_now()
        val = evaluate(net, sensors, dev, device, state['steps'], full=True)
        if val is None:
            switch()
        if state.get('arm')=='e7-full':
            # Compare with the E6 scores on intact sensors and the same 9,598 frames.
            sensors.mode='ideal'
            try:
                intact=evaluate(net,sensors,dev,device,state['steps'],full=True)
            finally:
                sensors.mode='async'
            if intact is None:
                switch()
            val['intact']=intact['fused']
        r, p = val['fused'], val['projected']
        score = (.32*r['f1']+.27*r['successor_recall']+.16*r['half']/max(1, r['target_lanes'])
                 +.1*r['edge_precision']+.10*p['successor_recall']+.05/(1+val['loss']))
        assert math.isfinite(score)
        state['history'].append(dict(val, epoch=epoch, score=score))
        if state['best'] is None or score > state['best_score']+.0001:
            state.update(best_score=score, best=epoch, stale=0)
            save_state(ROOT/'best.pt', dict(model=net.state_dict(), epoch=epoch, validation=val))
        else:
            state['stale'] += 1
        state.update(epoch=epoch+1, completed=epoch, frames=0, offset=0, slot=0)
        live('train')
        checkpoint_now()
    live('done')
    print('finished', state['completed'], 'best', state['best'])


def main():
    torch.set_num_threads(10)
    torch.manual_seed(SEED)
    train, dev = splits()
    sensors = Sensors()
    spec = ROOT/'experiment.json'
    arm = json.loads(spec.read_text())['arm'] if spec.exists() else 'fixed'
    net = Joint(gated=arm if arm!='fixed' else False)
    if sys.argv[1] == 'pilot':
        pilot(net, sensors, train, dev)
    else:
        train_full(net, sensors, train, dev, sys.argv[1])


if __name__ == '__main__':
    main()
