"""Factor the first two reads. This diagnostic never controls a vehicle."""
import sys
import json
import numpy as np
import torch
from data_acs_v154 import OUT, OLD, WEB
from train_acs_v153 import network, atomic
from metis_town15_live import NativeDrive


def raw_inputs(net,a):
    driver=NativeDrive.__new__(NativeDrive)
    driver.net=net
    driver.state=driver.last=None
    driver.count=0
    driver.policy='diagnostic'
    driver.local=True
    driver.laser_only=False
    data=[]
    def tap(module,args,kwargs):
        data.append(args[0])
        kwargs['expose_read']=True
        return args,kwargs
    out=[]
    def result(module,args,z):
        out.append((z['read'],z['xy'][0,1,0].item()))
    h=net.register_forward_pre_hook(tap,with_kwargs=True)
    g=net.register_forward_hook(result)
    for r in a:
        row=dict(sim_time_s=int(r['t'])*1e-6,vehicle=dict(speed_mps=float(r['speed'])),
                 imu=dict(gyro_radps=[0.,0.,-float(r['omega'])]))
        driver.step(int(r['frame']),row,r['accel'],torch.from_numpy(r['rgb']),r['cloud'],r['road'])
    h.remove()
    g.remove()
    return data,out


@torch.inference_mode()
def run(real):
    torch.set_num_threads(9)
    result={}
    for num in ('06','07'):
        base=OUT/'recheck'/num
        if real:
            inputs=[dict(np.load(base/f'reading-{k}.npz')) for k in (0,1)]
        else:
            a=dict(np.load(sorted((OUT/'drive').glob(f'drive-{num}-*.npz'))[-1]))
            with open(WEB/'drive'/num/'run.jsonl') as f:
                row=next(r for line in f if (r:=json.loads(line)).get('prediction'))
            p=row['prediction']['native']
            assert p['version']==2
            ego=p['ego_input']
            delta=int(row['sensor_frame']-a['frame'])
            assert 0<delta<=3
            # Sensitivity check only. Reuse the first measured pixels and cloud,
            # advance timestamps, inertial input and navigation to the next read.
            b=dict(a,t=a['t']+delta*50000,frame=row['sensor_frame'],speed=ego[0]*12,omega=ego[1],
                   accel=[ego[4]*6,-ego[5]*6,0],road=np.array(p['road'],dtype=np.float32))
            inputs=[a,b]
        result[num]={}
        for ver,root in [('v153',OLD),('v154',OUT)]:
            net=network('cpu',path=root/'model.pt').eval()
            raw,out=raw_inputs(net,inputs)
            (first,x0),(second,x1)=out
            car0,nav0=first[3:]
            car1,nav1=second[3:]
            def readout(sensor,c=car1,n=nav1):
                return net.readout(*sensor[:3],c,n)[0][0,1,0].item()
            changes={}
            for key,ix in [('valid',3),('delta',2),('speed',0),('accel',slice(4,6))]:
                c=car1.clone()
                c[:,ix]=car0[:,ix]
                changes[key]=readout(second,c)
            reset=net(raw[1],None)['xy'][0,1,0].item()
            rec=dict(x0=x0,x1=x1,restore=changes,restore_all_motion=readout(second,car0),
                     restore_road=readout(second,car1,nav0),restore_observation=readout(first),
                     no_memory=reset,first_speed=float(car0[0,0]*12),second_speed=float(car1[0,0]*12),
                     first_frame=int(inputs[0]['frame']),second_frame=int(inputs[1]['frame']))
            if real:
                rec.update(sim0=float(inputs[0]['xy'][1,0]),sim1=float(inputs[1]['xy'][1,0]))
            result[num][ver]=rec
            print(num,ver,rec)
            atomic(WEB/('repeat.json' if real else 'sensitivity.json'),result)
            del net,first,second,out,raw

if __name__=='__main__':
    run('repeat' in sys.argv)
