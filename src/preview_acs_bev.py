"""Refresh a complete development recording at fixed training milestones on CPU."""
import json
import time

import torch

from acs_bev import ACS
from acs_points import WEB, ROOT, manifest
from metis_joint_data import Sensors
from score_acs_bev import NEW, sequence, write_pack, report
from town15_fit_cache import atomic_json


def main():
    torch.set_num_threads(3)
    spec,_,dev = manifest()
    sensors = Sensors()
    e = next(e for e in dev if e['tag']=='dev-308')
    checkpoint = ROOT/'pair.pt'
    for milestone in (16,64,128,192):
        while True:
            if (WEB/'pair-error.json').exists() or (WEB/'scores.json').exists():
                return
            status = json.loads((WEB/'device.json').read_bytes())
            if status['device'] in ('done','error'):
                return
            track = json.loads((WEB/'pair.json').read_bytes())
            if track['windows']>=milestone and checkpoint.exists():
                # The trainer publishes by rename. Both members always share a single step.
                pair = torch.load(checkpoint,map_location='cpu',weights_only=True)
                assert pair['spec']==spec['sha']
                step = pair['progress']['step']
                if step>=spec['start']+milestone:
                    break
                del pair
            time.sleep(30)
        if step<=json.loads((WEB/'preview.json').read_bytes())['step']:
            del pair
            continue
        nets = {}
        for key in NEW:
            net = ACS(key=='e6')
            net.load_state_dict(pair[key]['model'])
            nets[key] = net.requires_grad_(False).eval()
        del pair
        rows,totals = sequence(e,nets,sensors,limit=e['end']-e['begin'])
        if (WEB/'scores.json').exists():
            return
        assert len(rows)==e['end']-e['begin']
        write_pack(WEB/'preview.json.gz',dict(tag=e['tag'],step=step,rows=rows))
        atomic_json(WEB/'preview.json',dict(tag=e['tag'],step=step,frames=len(rows),
                    summary={k:report(v) for k,v in totals.items()}))
        print(step,len(rows),flush=True)
        del nets


if __name__=='__main__':
    main()
