"""Replay identical fresh measurements through both raw-packet paths, without CARLA."""
import numpy as np
import cv2
import torch
from data_acs_v154 import OUT, OLD, WEB, read, clips, burst
from metis_town15_live import NativeDrive
from route_acs_v153 import atomic


@torch.inference_mode()
def check():
    cv2.setNumThreads(1)
    torch.set_num_threads(9)
    report=[]
    for c in list(clips('rgb','train',False))[:2]:
        model=NativeDrive(torch.load(OLD/'model.pt',map_location='cpu',weights_only=True),'cpu',None)
        folder=OUT/'rgb'/c.stats['id']
        rows=read(folder/'record.json')['rows']
        cached=np.load(OUT/'features'/(c.e['tag']+'.npz'))['v153']
        raw,_,_=burst(c,0,3)
        reference=model.net(raw)['xy'].float()
        live=[]
        for i,r in enumerate(rows[:3]):
            rgb=c.packet(i)['rgb'].permute(0,3,1,2).contiguous()
            cloud=np.load(folder/r['files']['lidar'])
            measured={k:r[k] for k in ('sim_time_s','vehicle','imu')}
            model.step(r['frame'],measured,r['imu']['accelerometer_mps2'],rgb,cloud,c.steps[i].road)
            live.append(model.debug['local_left_m'])
        actual=torch.tensor(live)
        error=float((reference-actual).abs().max())
        mixed=float((actual-torch.from_numpy(cached[:3])).abs().max())
        entry=dict(tag=c.e['tag'],same_precision_max_m=error,mixed_max_m=mixed,
                   batch=reference[:,1,0].tolist(),live=actual[:,1,0].tolist(),mixed=cached[:3,1,0].tolist())
        print(entry)
        report.append(entry)
        atomic(WEB/'parity.json',report)
        torch.testing.assert_close(actual,reference,rtol=.001,atol=.001)
    assert len(report)==2

if __name__=='__main__':
    check()
