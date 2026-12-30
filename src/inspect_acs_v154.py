"""Paired offline first-read ablation. No feedback into training or the simulator."""
import numpy as np
import torch
from data_acs_v154 import OUT, OLD, WEB, clips
from train_acs_v153 import network, atomic
from metis_town15_live import NativeDrive


@torch.inference_mode()
def run():
    torch.set_num_threads(10)
    ref=next(clips('rgb','train')).steps[0]
    cases={}
    for release,root in [('v153',OLD),('v154',OUT)]:
        net=network('cpu',path=root/'model.pt').eval()
        for mode in ('drive','rolling'):
            for num in ('06','07'):
                name=mode+num
                path=sorted((OUT/'drive').glob(f'{mode}-{num}-*.npz'))[-1]
                a=dict(np.load(path))
                driver=NativeDrive.__new__(NativeDrive)
                driver.net=net
                driver.state=driver.last=None
                driver.count=0
                driver.policy='diagnostic'
                driver.local=True
                driver.laser_only=False
                row=dict(sim_time_s=int(a['t'])*1e-6,vehicle=dict(speed_mps=float(a['speed'])),
                         imu=dict(gyro_radps=[0.,0.,-float(a['omega'])]))
                raw=[]
                hook=net.register_forward_pre_hook(lambda m,args:raw.append(args[0]))
                driver.step(int(a['frame']),row,a['accel'],torch.from_numpy(a['rgb']),a['cloud'],a['road'])
                hook.remove()
                o=net(raw[0],expose_read=True)
                X,ages,stamp,ego,route=o['read']
                base=o['xy'][0].clone()
                variants={}
                # Single-factor replacement with a real launch observation from
                # the first training corridor. No targets, no live intervention.
                for key in ('accel','motion','road'):
                    car=ego.clone()
                    nav=route.clone()
                    if key=='accel':
                        car[:,4:]=car.new_tensor(ref.motion[2:])
                    elif key=='motion':
                        car[:]=car.new_tensor((*ref.ego,*ref.motion))
                    else:
                        nav[:]=torch.from_numpy(ref.road)
                    z=net.readout(X,ages,stamp,car,nav)[0][0]
                    variants[key]=[float(z[1,0]),float(z[-1,1])]
                replay=float(np.max(abs(a['xy']-base.numpy())))
                result=dict(input=ego[0].tolist(),original=float(base[1,0]),left3=float(base[-1,1]),
                            simulated=float(a['xy'][1,0]),replay_max_error=replay if release=='v154' else None,
                            replacements=variants)
                print(release,name,result)
                cases.setdefault(name,{})[release]=result
                atomic(WEB/'inputs.json',cases)


if __name__=='__main__':
    run()
