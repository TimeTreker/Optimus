"""Cache current-only observations and aligned sensor features. No SD or target input."""
import json
import sys
import time

import numpy as np
import torch

from memory5k_inputs import CKPT
from metis_sensors import sensor_features, graph_logits
from prepare_fusion5k import ROOT, RIG, base_scene, arr, read, digest, atomic_json
from topology_v5_data import check, OUT, MANIFEST


@torch.inference_mode()
def encode(pilot):
    torch.set_num_threads(12)
    torch.backends.mha.set_fastpath_enabled(False)
    if pilot:
        check()
    audit = read(OUT / 'check.json')
    assert len(audit['locked']) == 6 and audit['min_distance_m'] >= 68
    assert audit['inputs']['manifest'] == digest(ROOT / 'samples.json') == MANIFEST
    assert audit['inputs']['checkpoint'] == digest(CKPT)
    if not pilot:
        assert read(OUT / 'pilot/complete.json')['inputs'] == audit['inputs']
    dst = OUT / ('pilot' if pilot else 'sensors')
    dst.mkdir()
    rows = read(ROOT / 'samples.json')
    prev = np.asarray([s['previous'] for s in rows])
    rgb, dino, lidar, motion, returns = map(arr, ('rgb', 'dino', 'lidar', 'motion', 'returns'))
    scene, _ = base_scene(CKPT)
    scene.to(memory_format=torch.channels_last).eval().requires_grad_(False)
    n = 20 if pilot else 5000
    maps = {}
    started = time.monotonic()
    with (dst / 'direct.jsonl').open('x') as fh:
        for start in range(0, n, 20):
            ids = np.arange(start, min(start + 20, n))
            times, back = np.unique(np.stack([prev[ids], ids], 1), return_inverse=True)
            pair = torch.as_tensor(back.reshape(-1, 2))
            images = torch.from_numpy(rgb[times]).flatten(0, 1).float().contiguous(
                memory_format=torch.channels_last) / 255.
            features = torch.from_numpy(dino[times]).flatten(0, 1).float()
            laser = torch.from_numpy(lidar[times]).float()
            enc = scene.encoder
            hints = enc.camera_parameters(RIG).expand(len(times), -1, -1)
            with torch.autocast('cpu', dtype=torch.bfloat16):
                top, fine, _ = enc.camera_lift(images, features, laser, 4, True, hints)
                spatial = enc.fuse(torch.cat((top, laser), 1))
            step = torch.from_numpy(motion[ids]).float()
            current = torch.from_numpy(returns[ids]).float()
            shared, detail, direct, field = sensor_features(
                scene, spatial[pair].float(), fine[pair].float(), step, current)
            if pilot:
                # Perturb the entire visual past. Evidence and visibility must be identical.
                changed = spatial[pair].float()
                changed[:, 0].zero_()
                fine2 = fine[pair].float()
                fine2[:, 0].zero_()
                alt, _, independent, surface = sensor_features(scene, changed, fine2, step + 1., current)
                assert not torch.equal(shared, alt)
                torch.testing.assert_close(field, surface, rtol=0, atol=0)
                for key, val in direct['traffic']['lanes'].items():
                    torch.testing.assert_close(val, independent['traffic']['lanes'][key], rtol=0, atol=0)
                for key, val in graph_logits(scene, shared, detail).items():
                    torch.testing.assert_close(val, scene.traffic(shared, detail)['lanes'][key])
            for name, val in [('shared', shared), ('detail', detail), ('field', field)]:
                if name not in maps:
                    maps[name] = np.lib.format.open_memmap(dst / (name + '.npy'), 'w+', dtype='f4',
                                                          shape=(n, *val.shape[1:]))
                assert torch.isfinite(val).all()
                maps[name][ids] = val.numpy()
            for j in range(len(ids)):
                graph = scene.traffic.graph.decode(direct['traffic']['lanes'], j)
                print(json.dumps(graph, separators=(',', ':'), allow_nan=False), file=fh)
            if start % 500 == 0:
                print(start + len(ids), 'of', n, 'seconds', round(time.monotonic() - started, 2))
        for a in maps.values():
            a.flush()
    atomic_json(dst / 'complete.json', dict(inputs=audit['inputs'], frames=n,
                thresholds=scene.traffic.graph.decode_thresholds))
    print('OK', n, 'frames', round(time.monotonic() - started, 2), 's')


if __name__ == '__main__':
    encode(sys.argv[1] == 'pilot')
