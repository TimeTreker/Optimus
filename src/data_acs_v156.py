"""Town15 correction drives. The calibration and input adapter are unchanged."""
from pathlib import Path
from acs_native_data import read
from data_acs_v154 import Capture as Recorded, OUT as ANCHOR, OLD, burst, clips as starts
from data_acs_v155 import OUT as PREVIOUS, clips as bends
OUT=Path('/out56')
WEB=OUT/'web'
N=126
WINDOW=6
MODELS={'v154':ANCHOR, 'v155':PREVIOUS, 'mean':Path('/mean'), 'v156':OUT}


def fresh(split):
    for site in read(OUT/'corridors.json'):
        if split!=site['split']:
            continue
        for variant in ('launch','recover'):
            rec=read(OUT/'rgb'/(site['tag']+'-'+variant)/'record.json')
            if rec['stats']['valid']:
                clip=Recorded(site,'rgb',variant,root=OUT)
                clip.e['tag']='new-'+clip.e['tag']
                assert clip.valid[:N].all()
                yield clip
