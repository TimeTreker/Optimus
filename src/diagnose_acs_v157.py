"""Only read this run's telemetry after model selection."""
from pathlib import Path
from diagnose_acs_v156 import run
from route_acs_v153 import atomic

root=Path('/out57/web')
trials={}
for mode in ('drive','rolling'):
    for number in ('06','07'):
        tag=mode+number
        record=run(root/'v157'/mode/number)
        trials[tag]=record['stats']
        atomic(root/'v157'/(tag+'.json'),record)
        print(tag,record['stats'])
atomic(root/'final.json',dict(v157=trials))
