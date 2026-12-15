"""Replay paired differences without treating adjacent frames as independent paths."""
import subprocess

import numpy as np
from topology_v5_data import OUT, atomic_json, digest, read

subprocess.run(['bash','-n','run_topology_v11.sh'],check=True)
m = read(OUT/'metrics.json')
t = read(OUT/'training.json')
h = read(OUT/'held-review.json')
assert t['complete'] and len(t['history'])==18
assert all(row['frames']==t['frames']>=300000 for row in t['history'])
assert digest(OUT/'best.pt')==t['checkpoint']==m['checkpoint']==h['totals']['checkpoint']
b = m['by_clip']
assert len(b)==50
draws = np.random.default_rng(151221).integers(0,len(b),(10000,len(b)))
summary = {}
for k in ('tp','half','true_edges'):
    d = np.array([j['all16']['brief'][k]-j['all16']['steady'][k] for j in b])
    summary[k] = dict(change=int(d.sum()),up=int((d>0).sum()),down=int((d<0).sum()),
                      ci=np.quantile(d[draws].sum(1),[.025,.975]).tolist())
summary['local'] = m['actions']['all16']['brief']
summary['paths'] = [h['improved'],h['regressed']]
metrics = ('tp','f1','half','true_edges','successor_recall')
groups = ('automatic','blackout','phase-9','recovery','handoff','all16')
summary['metrics'] = {k:[[m['groups'][k][arm][mtr] for mtr in metrics] for arm in ('steady','brief')]
                      for k in groups}
summary['phase'] = [[m['groups']['phase-'+str(k)]['brief'][name]-m['groups']['phase-'+str(k)]['steady'][name]
                     for name in ('tp','half','true_edges')] for k in range(20,26)]
atomic_json(OUT/'changes.json',summary)
print(summary)
