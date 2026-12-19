"""Frozen checkpoint comparisons on the existing development split. Never used as a training input."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from metis_joint_data import Clip, Sensors, splits
from metis_joint import Joint
from score_metis_v2 import measure, report
from train_metis_joint import SEED
from town15_fit_cache import atomic_json


CUTS = (.0, .2, .35, .45, .55, .65, .75, .85)
GROUPS = dict(
    dino=('scene.encoder.image.backbone.',),
    lift=('scene.encoder.camera_lift.', 'scene.encoder.fuse.', 'scene.encoder.image.detail.',
          'scene.encoder.image.context.', 'scene.encoder.image.normalize.'),
    temporal=('scene.encoder.history_match.',),
    map=('map.', 'retain.'),
    context=('native.', 'compress.', 'mix.', 'hint.', 'wide.'),
    head=('scene.traffic.graph.',),
    presence=('scene.traffic.graph.existence.',),
    fusion=('scene.traffic.fusion.',),
    encoder=('scene.encoder.',),
)


def metrics(q, scores, links, y, known, edges, cut):
    ids = np.flatnonzero(scores >= cut)
    pred = q[ids]
    d = np.linalg.norm(pred[:, None]-y[None], axis=-1).mean(-1)
    adj = links[np.ix_(ids, ids)] >= .7
    np.fill_diagonal(adj, False)
    cnt, _ = measure(pred, adj, ids, y, known, edges)
    # Separate threshold misses from crowded assignments and genuinely distant geometry.
    closest = d.min(1, initial=np.inf)
    dist = d.min(0, initial=np.inf)
    cnt.update(distant=int((closest > 1.).sum()), conflicts=int((closest <= 1.).sum()-cnt['tp']),
               uncovered=int((dist > 1.).sum()), tight=int((dist <= .5).sum()),
               confident=int((scores >= .7).sum()), score_sum=float(scores.sum()))
    return cnt


@torch.no_grad()
def assess(net, batches, store_arrays=False, all_cuts=True):
    memory = None
    total, direct = {cut: Counter() for cut in (CUTS if all_cuts else (.35,))}, Counter()
    saved = []
    for x, y in batches:
        out = net(x, memory)
        memory = out['memory']
        values = {}
        for key in ('direct', 'fused'):
            result = out[key]['traffic']['lanes']
            values[key] = [result[k].float().cpu().numpy() if k == 'center' else
                           result[k].float().sigmoid().cpu().numpy() for k in ('center', 'presence', 'edges')]
        labels, links, counts = (y[k].cpu().numpy() for k in ('lane_geometry', 'lane_links', 'lane_count'))
        for i, n in enumerate(counts):
            truth = labels[i, :n, 0].astype('f4'), *links[i, :, :n, :n]
            p = tuple(v[i] for v in values['fused'])
            for cut in total:
                total[cut].update(metrics(*p, *truth, cut))
            direct.update(metrics(*(v[i] for v in values['direct']), *truth, .35))
        if store_arrays:
            saved.append([*values['fused'], labels[:, :, 0], links, counts])
    raw = [np.concatenate(m) for m in zip(*saved)] if saved else []
    return dict(cuts={str(k):report(v) for k, v in total.items()}, direct=report(direct)), raw


def batch_list(clip, device):
    begin = clip.size//2-16
    return [clip.batch(i, i+8, device) for i in range(begin, begin+32, 8)]


def audit(folder, device):
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    _, dev = splits()
    sensors = Sensors()
    net = Joint().eval()
    assert net.scene.traffic.graph.decode_thresholds == dict(lane_threshold=.35, edge_threshold=.7)
    initial = {k: v.clone() for k, v in net.state_dict().items()}
    ckpt = torch.load(folder/'anchor.pt', map_location='cpu', weights_only=True)
    step, trained = ckpt['state']['steps'], ckpt['model']
    del ckpt
    clip = Clip(next(e for e in dev if e['tag'] == 'dev-308'), sensors)
    batches = batch_list(clip, device)
    net.to(device)
    data = dict(step=step, tag='dev-308', rows={})
    for name, prefixes in [('initial', ('',)), ('trained', ()), *GROUPS.items()]:
        state = {k: initial[k] if k.startswith(prefixes) else v for k, v in trained.items()}
        net.load_state_dict(state)
        both = name in ('initial', 'trained')
        result, arrays = assess(net, batches, both, both)
        if arrays:
            np.savez(folder/(name+'.npz'), q=arrays[0], confidence=arrays[1], edges=arrays[2],
                     truth=arrays[3], links=arrays[4], counts=arrays[5])
        data['rows'][name] = result
        v = result['cuts']['0.35']
        print(step, name, v['pred'], v['tp'], v['half'], v['true_edges'], round(v['f1'], 4), flush=True)
        atomic_json(folder/'ablation.json', data)


if __name__ == '__main__':
    audit(Path(sys.argv[1]), sys.argv[2])
