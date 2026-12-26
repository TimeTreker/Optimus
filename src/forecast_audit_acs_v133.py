"""Compare future BEV predictions with keeping the current output fixed.

Replay only. Reference states are projected into the current ego frame.
They never enter the model or the baseline.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import torch
from acs_v12_labels import Stream
from report_acs_v133 import WEB, read, put
from review_acs_v131_final import mask
from targets_acs_v133 import HORIZONS, Supervision


def audit(job):
    folder, entry, n = job
    ref = Supervision(Stream(entry, 0, hold=-1, drop=False))
    totals = {h: Counter() for h in HORIZONS}
    for i in range(n):
        row = read(folder / f'{i}.json')
        assert row['index'] == i and row['tag'] == entry['tag']
        if not row['valid']:
            continue
        current = ref.state(i)
        baseline = (mask(row['masks']['joint']) & 3) == 2
        for h in HORIZONS:
            labels = ref.future(i, h)
            occupied = labels == 2
            clear = labels == 1
            assert np.all((labels == 0) | occupied | clear)
            # round(255*p) >= 128 is the export of the .5 cutoff.
            predicted = mask(row['layers'][f't{h}']) >= 128
            added = (current == 1) & occupied
            removed = (current == 2) & clear
            count = totals[h]
            count.update(gt=int(occupied.sum()), free=int(clear.sum()),
                         added=int(added.sum()), removed=int(removed.sum()))
            for k, output in [('model', predicted), ('fixed', baseline)]:
                count[k + '_tp'] += int((output & occupied).sum())
                count[k + '_fp'] += int((output & clear).sum())
                count[k + '_added_hit'] += int((output & added).sum())
                count[k + '_removed_fp'] += int((output & removed).sum())
    return totals


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    manifest = read(Path('/job/manifest.json'))
    db = {row['tag']: row for row in manifest['train'] + manifest['dev']}
    report = read(WEB / 'report-45.json')
    result = dict(checkpoint=report['checkpoint'])
    for cohort, keys in [('held', ('t45a', 't45b')), ('dev', ('t45dev',))]:
        jobs = []
        for key in keys:
            folder = WEB / 'review' / key
            assert read(folder / 'ready.json') == report['checkpoint']
            for item in read(folder / (key + '.json'))['clips']:
                tag = item['tag']
                jobs.append((folder / tag, db[tag], item['n']))
        assert sum(j[2] for j in jobs) == dict(held=3894, dev=9598)[cohort]
        rows = {h: Counter() for h in HORIZONS}
        with ProcessPoolExecutor(max_workers=5) as pool:
            for totals in pool.map(audit, jobs):
                for h in HORIZONS:
                    rows[h].update(totals[h])
        for h, row in rows.items():
            expected = report['auxiliary'][cohort]['tasks'][f'future{h}']
            assert row['gt'] == expected['gt']
            for metric in ('tp', 'fp'):
                assert row['model_' + metric] == expected[metric], (cohort, h, metric, row, expected)
            for method in ('fixed', 'model'):
                row[method + '_iou'] = row[method + '_tp'] / (row['gt'] + row[method + '_fp'])
            print(cohort, h, dict(row), flush=True)
        result[cohort] = rows
    put(WEB / 'forecast-check.json', result)


if __name__ == '__main__':
    main()
