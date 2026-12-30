"""Read-only baselines and paired 10 Hz telemetry for the current runs."""
import sys
from pathlib import Path
from route_acs_v153 import atomic
from acs_native_data import read
from trace_acs_v154 import frames

web=Path('/out55/web')
prior=read('/out54/web/comparison.json')
results={k:prior[k] for k in ('v153','v154')}
if 'final' in sys.argv:
    results['v155']={m+i:frames('v155',web,m,i) for m in ('drive','rolling') for i in ('06','07')}
    atomic(web/'comparison.json',results)
else:
    atomic(web/'baseline.json',results)
