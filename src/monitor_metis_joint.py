"""Host-only resource monitor. All model code runs in disposable Docker workers."""
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(os.environ.get('METIS_JOINT_RUN', '/joint')).resolve()
WEB = ROOT/'viewer'
PERIOD = 1800
SWITCH = ROOT/'yield-request'
stopping = False


def save(name, obj):
    temp = WEB/(name+'.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False)+'\n')
    temp.replace(WEB/(name+'.json'))


def query(what, fields):
    output = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-'+what+'='+fields,
                                      '--format=csv,noheader,nounits'], text=True, timeout=12)
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def classify(gpu, processes, own=None):
    total, used, free, util = map(int, gpu)
    other, desktop = [], []
    for pid, name, size in processes:
        if own is not None and int(pid) in own:
            continue
        if Path(name).name == 'ptyxis' and int(size) <= 64:
            desktop.append(int(pid))
        else:
            other.append(int(pid))
    allowed = not other and (own is not None or (free >= 28000 and used < 3000 and util < 10))
    return dict(free=free, used=used, total=total, util=util, foreign=other, desktop=desktop, allowed=allowed)


def idle_desktop_pid(pid,name,size):
    # Idle desktop windows can hold C+G contexts. Fail closed without telemetry.
    if not (os.getenv('ACS133_RUN') or os.getenv('ACS132_RUN') or os.getenv('ACS131_RUN') or os.getenv('ACS130_RUN') or os.getenv('ACS117_RUN') or os.getenv('ACS116_RUN') or os.getenv('ACS115_RUN') or os.getenv('ACS114_RUN') or os.getenv('ACS113_RUN') or os.getenv('ACS112_RUN') or os.getenv('ACS111_RUN') or os.getenv('ACS110_RUN') or os.getenv('ACS19_RUN') or os.getenv('ACS18_RUN') or os.getenv('ACS16_RUN')):
        return False
    if name.startswith('/usr/lib/claude-desktop/claude-desktop --type=gpu-process '):
        limit=128
    elif (os.getenv('ACS133_RUN') or os.getenv('ACS132_RUN') or os.getenv('ACS131_RUN')) and name in ('/usr/bin/nautilus','/usr/bin/papers'):
        # NVIDIA reports these GTK windows as compute clients. Verify each binary.
        if Path('/proc',str(int(pid)),'exe').resolve()!=Path(name):
            return False
        limit=64
    else:
        return False
    if int(size)>limit:
        return False
    sample=subprocess.check_output(['nvidia-smi','pmon','-i','0','-c','1','-s','um'],
                                   text=True,timeout=6)
    return any(len(row)>9 and row[1]==str(pid) and row[2]=='C+G' and
               row[3] in ('-','0','1','2') and int(row[9])<=limit
               for row in (line.split() for line in sample.splitlines()))


def probe(own=None):
    try:
        info, = query('gpu', 'memory.total,memory.used,memory.free,utilization.gpu')
        apps = query('compute-apps', 'pid,process_name,used_gpu_memory')
        idle={int(pid) for pid,name,size in apps if idle_desktop_pid(pid,name,size)}
        result = classify(info, [r for r in apps if int(r[0]) not in idle], own)
        result['desktop'].extend(sorted(idle))
    except Exception as exc:
        result = dict(allowed=False, error=str(exc))
    return dict(result, checked=time.time())


def signal_stop(*_):
    global stopping
    stopping = True


def monitor():
    with (ROOT/'monitor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        run_workers()


def run_workers():
    signal.signal(signal.SIGTERM, signal_stop)
    signal.signal(signal.SIGINT, signal_stop)
    while not stopping:
        SWITCH.unlink(missing_ok=True)
        state = probe()
        device = 'cuda' if state['allowed'] else 'cpu'
        state.update(device=device, next=state['checked']+PERIOD)
        save('device', state)
        print(state, flush=True)
        proc = subprocess.Popen(['bash', 'src/run_metis_joint.sh', device])
        while proc.poll() is None:
            if stopping:
                SWITCH.touch()
            if not SWITCH.exists() and time.time() >= state['next']:
                own = None
                if device == 'cuda':
                    try:
                        pids = subprocess.check_output(['docker', 'top', 'optimus-'+ROOT.name+'-cuda',
                                                        '-eo', 'pid'], text=True, timeout=10)
                        own = set(map(int, pids.split()[1:])) or None
                    except (ValueError, subprocess.SubprocessError):
                        own = None
                state = probe(own)
                state.update(device=device, next=state['checked']+PERIOD)
                if state['allowed'] != (device == 'cuda'):
                    SWITCH.touch()
                    state.update(switching=True)
                save('device', state)
                print(state, flush=True)
            time.sleep(2)
        if stopping or proc.returncode == 0:
            save('device', dict(state, device='stopped' if stopping else 'done', next=None))
            return
        if proc.returncode != 75:
            save('device', dict(state, device='error', next=None, code=proc.returncode))
            raise RuntimeError('trainer exited with status '+str(proc.returncode))


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        print(probe())

    else:
        assert ROOT.parent == Path('/mnt/DATA/optimus-town15') and ROOT.name.startswith('metis-joint-')
        monitor()
