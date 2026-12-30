"""V1.55 long sequences. Shared sensor adapter with independent storage."""
from pathlib import Path
from acs_native_data import read
from data_acs_v154 import Capture as Physical, OUT as PREV, OLD, burst, clips as starts

OUT=Path('/out55')
WEB=OUT/'web'
N=126


class Capture(Physical):
    def __init__(self,site,mode,variant='recover'):
        super().__init__(site,mode,variant,root=OUT)


def clips(mode,split=None,complete=True):
    for site in read(OUT/'corridors.json'):
        if split and site['split']!=split:
            continue
        p=OUT/mode/(site['tag']+'-recover')/'record.json'
        if not complete and not p.exists():
            continue
        if read(p)['stats']['valid']:
            yield Capture(site,mode)
