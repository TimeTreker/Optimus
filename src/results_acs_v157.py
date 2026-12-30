"""Portable, small Town15 evaluation artifact. No sensor data or host paths."""
import hashlib
import json
from pathlib import Path
from route_acs_v153 import atomic


def run(root):
    def load(name):
        return json.loads((root/(name+'.json')).read_bytes())

    results=load('eval')
    selection=load('milestone')
    stats=load('scorecard')
    exposure=load('exposure')
    trials={**load('reference'),**load('final')}
    weights=results['weights']
    assert results['complete'] and results['frames']==9598
    assert selection['frozen'] and selection['weight']==weights['v157']
    assert selection['weight']==hashlib.sha256((root.parent/'model.pt').read_bytes()).hexdigest()
    assert stats['selected']==selection['best'] and stats['train'][-1]['unique']==exposure['unique']['frames']
    assert sum(r['n'] for r in stats['train'])==exposure['total']['frames']
    assert set(weights)==set(trials)=={'v155','v156','v157'}
    fields=('result','distance','goal','collisions','lidar','stale','start','side','cross','ticks','updates','x1')
    closed={}
    for version,records in trials.items():
        assert set(records)=={'drive06','drive07','rolling06','rolling07'}
        closed[version]={case:{k:r[k] for k in fields} for case,r in records.items()}
    record=dict(dataset='CARLA Town15',weights_sha256=weights,train=stats['train'],
                exposure=exposure,selection=selection,held_passed=stats['held_passed'],
                units=dict(speed='m/s',heading='deg',curvature='1/m',distance='m',time='s'),
                groups=results['groups'],horizons=stats['horizons'],episodes=stats['episodes']['total'],
                dev_paired=stats['comparisons'],queue_paired=stats['queue'],closed_loop=closed)
    json.dumps(record,allow_nan=False)
    atomic(root/'results.json',record)
    print('verified',selection['best'],results['total'],len(trials)*4,'trials')


if __name__=='__main__':
    run(Path('/out57/web'))
