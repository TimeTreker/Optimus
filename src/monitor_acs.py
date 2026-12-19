"""Host resource checks only. Train and score exclusively in Docker."""
import fcntl
import json
import subprocess
import time
from monitor_metis_joint import ROOT, WEB, SWITCH, probe, save, PERIOD


def worker(stage, device):
    p = subprocess.Popen(['bash','src/run_metis_joint.sh','acs-'+stage,device])
    check = 0
    while p.poll() is None:
        if time.time()>=check and not SWITCH.exists():
            own = None
            if device=='cuda':
                try:
                    lines = subprocess.check_output(['docker','top','optimus-'+ROOT.name+'-acs-'+stage,
                                    '-eo','pid'],text=True,timeout=15).splitlines()
                    own = set(map(int,lines[1:])) or None
                except (ValueError,subprocess.SubprocessError):
                    pass
            info = probe(own)
            check = time.time()+(PERIOD if device=='cpu' else 45)
            save('device',dict(info,device=device,stage=stage,next=check if stage=='pair' else None))
            if stage=='pair' and info['allowed']!=(device=='cuda'):
                SWITCH.touch()
        time.sleep(3)
    return p.returncode


def monitor():
    assert ROOT.parent.name=='optimus-town15' and ROOT.name.startswith('metis-joint-')
    assert (WEB/'pilot.json').exists()
    with (ROOT/'monitor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        try:
            while not all((ROOT/(arm+'.pt')).exists() for arm in ('e4','e6')):
                SWITCH.unlink(missing_ok=True)
                device = 'cuda' if probe()['allowed'] else 'cpu'
                rc = worker('pair',device)
                if rc not in (0,75):
                    raise RuntimeError(('pair',rc))
            SWITCH.unlink(missing_ok=True)
            # Existing baseline metrics and clip packs are from the CPU backend.
            if worker('score','cpu')!=0:
                raise RuntimeError('evaluation failed')
            assert json.loads((WEB/'scores.json').read_bytes())['frames']==9598
            save('device',dict(device='done',stage='done',next=None))
        except Exception as e:
            save('device',dict(device='error',stage='error',next=None,reason=str(e)))
            raise


if __name__=='__main__':
    monitor()
