"""Replay the saved marking heads on the same Town15 training frames as an existing viewer."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import re

import numpy as np
import torch

from bev_policy import camera_size, matches_sensor_rig
from bev_vector_recordings import VectorRecordings, temporal_inputs
from export_marking_geometry_viewer import pack_vectors, road_surface
from traffic_vectors import RecordedTrafficVectors, SIZE, peak_candidates
from train_joint_bev import load_model
from train_marking_geometry import CLASSES, HOST_BATCH, encode, raw_predictions

MODELS = ('starting', 'original_loss', 'geometry')


def inspect_grids(head, raw, thresholds, labels):
    known = {kind:torch.from_numpy(np.stack([item[3][CLASSES.index(kind)] for item in labels]))
             for kind in thresholds}
    raw = {kind:raw[kind].cpu() for kind in thresholds}
    scores = {kind:values[:, 0].sigmoid() for kind, values in raw.items()}
    candidates = {}
    for kind, values in raw.items():
        values[:, 0].masked_fill_(~known[kind], -torch.inf)
        peaks, _, cells = peak_candidates(values[:, 0].sigmoid())
        candidates[kind] = peaks, [set(row) for row in cells.tolist()]
    predictions = head.decode(raw, thresholds, include_cells=True)
    diagnostics = []
    for batch, ((_, targets, _, _), vectors) in enumerate(zip(labels, predictions, strict=True)):
        selected = [{key:record[key] for key in ('kind', 'cell', 'score')} for record in vectors]
        selected_keys = {(item['kind'], *item['cell']) for item in selected}
        truth = []
        for kind, threshold in thresholds.items():
            peaks, top_cells = candidates[kind]
            for cell in targets[CLASSES.index(kind)]:
                if cell < 0:
                    continue
                row, col = divmod(int(cell), SIZE[1])
                score = float(scores[kind][batch, row, col])
                if (kind, row, col) in selected_keys:
                    reason = 'selected'
                elif not known[kind][batch, row, col]:
                    reason = 'ignored'
                elif score < threshold:
                    reason = 'below'
                elif not peaks[batch, row, col]:
                    reason = 'neighbor'
                elif cell not in top_cells[batch]:
                    reason = 'capacity'
                else:
                    reason = 'geometry'
                truth.append({'kind':kind, 'cell':[row, col], 'score':score, 'threshold':threshold, 'reason':reason})
        diagnostics.append({'selected':selected, 'truth':truth})
    return predictions, diagnostics


@torch.inference_mode()
def export(args):
    match = re.search(r'<script id="replay" type="application/json">(.*?)</script>', args.viewer.read_text(), re.S)
    if match is None:
        raise ValueError('The existing viewer has no replay payload')
    frames = json.loads(match[1])['train']
    run = json.loads((args.run / 'report.json').read_text())
    replay = json.loads((args.run / 'replay.json').read_text())['train']
    by_id = {(item['site'], item['frame']):item for item in replay}
    routes = defaultdict(dict)
    for frame in frames:
        site, capture = frame['site'], frame['frame']
        entry = by_id[site, capture]
        annotations = [(item['kind'], np.asarray(item['points']).round(2).tolist()) for item in entry['expected']]
        displayed = [(item['kind'], item['points']) for item in frame['reference']]
        if frame['camera'] != entry['camera'] or displayed != annotations:
            raise ValueError(f'Mismatched source annotation for {site}/{capture}')
        if capture in routes[site]:
            raise ValueError(f'Duplicate source frame {site}/{capture}')
        routes[site][capture] = frame, entry

    checkpoint = torch.load(run['starting_checkpoint'], map_location='cpu', weights_only=True)
    model = load_model(checkpoint).eval()
    model.image.cpu_bf16 = True
    base = RecordedTrafficVectors(checkpoint['traffic_vectors'], checkpoint['calibration'])
    ((head, _, temporal),) = base.heads
    if not (base.learned_detail and temporal and model.high_res_detail_config):
        raise ValueError('Expected the V8 traffic-detail head')
    heads = {'starting':head}
    epochs = {'starting':None}
    thresholds = {name:run['results'][name]['train']['thresholds'] for name in MODELS}
    for name in MODELS[1:]:
        weights = torch.load(args.run / f'{name}.pt', map_location='cpu', weights_only=True)
        if weights['epoch'] != run['results'][name]['best_epoch'] or weights['thresholds'] != thresholds[name]:
            raise ValueError(f'Checkpoint and report disagree for {name}')
        heads[name] = deepcopy(head).eval()
        heads[name].load_state_dict(weights['weights'])
        epochs[name] = weights['epoch']

    centers = head.centers.numpy()
    diagnostics_totals = {name:Counter() for name in MODELS}
    print(json.dumps({'frames':len(frames), 'routes':len(routes), 'epochs':epochs}), flush=True)
    for site, requested in routes.items():
        directory = args.collection / 'train' / site
        data = VectorRecordings([directory], True, camera_size(checkpoint), site_map='Town15')
        if data.routes[0]['map_sha256'] != run['map_sha256'] or not matches_sensor_rig(data.calibration, checkpoint):
            raise ValueError(f'Incompatible Town15 recording at {site}')
        episode, = data.episodes
        indices = [i for i, row in enumerate(episode['rows']) if row['frame'] in requested]
        if len(indices) != len(requested):
            raise ValueError(f'Training frame IDs changed at {site}')
        for start in range(0, len(indices), HOST_BATCH):
            part = indices[start:start+HOST_BATCH]
            entries = [requested[episode['rows'][index]['frame']] for index in part]
            calibration = model.camera_parameters(data.calibration)
            bev, detail = model.encode_bev(*temporal_inputs(episode, part), return_detail=True,
                                           camera_calibration=calibration)
            spatial = (bev.half(), detail.half())
            labels = [encode(entry['expected'], entry['uncertain'], centers) for _, entry in entries]
            surfaces = [road_surface(np.load(directory / entry['row']['files']['lidar'], allow_pickle=False),
                                     data.calibration['lidar']) for _, entry in entries]
            for name, candidate in heads.items():
                raw = raw_predictions(candidate, spatial, torch.device('cpu'))
                vectors, diagnostics = inspect_grids(candidate, raw, thresholds[name], labels)
                for (frame, entry), predictions, grid, surface in zip(entries, vectors, diagnostics, surfaces, strict=True):
                    frame.setdefault('grids', {})[name] = grid
                    frame['models'][name]['free'] = pack_vectors(predictions, data.calibration[frame['camera']], surface)
                    diagnostics_totals[name].update(item['reason'] for item in grid['truth'])
                    if len(predictions) != len(entry['model'][name]['free']):
                        diagnostics_totals[name]['changed_prediction_count'] += 1
        print(json.dumps({'site':site, 'frames':len(indices)}), flush=True)

    template = Path(__file__).with_name('marking_geometry_viewer.html').read_text()
    result = {'train':frames, 'gridReview':{'size':SIZE, 'epochs':epochs, 'thresholds':thresholds}}
    payload = json.dumps(result, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    with args.output.open('x') as stream:
        stream.write(template.replace('%%REPLAY%%', payload))
    print(json.dumps(diagnostics_totals), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--viewer', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    export(args)


if __name__ == '__main__':
    main()
