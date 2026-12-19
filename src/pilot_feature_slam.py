"""Tiny training-recording sanity test. Estimate first, open held-out poses afterwards."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import cv2
import torch

from check_guarded_map import trajectory,check_motion
from feature_slam import FeatureMap,MAP_RUNS
from metis_joint_data import splits,Clip,Sensors
from metis_inference import load_checkpoint
from town15_scene_targets import sensor_motion


@torch.inference_mode()
def sample(e):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    net,step=load_checkpoint(Path('/joint/guarded.pt'))
    clip=Clip(e,Sensors(),inputs_only=True)
    modes={k:FeatureMap(k) for k in MAP_RUNS}
    memory=None
    rows=[]
    end=min(72,clip.size)
    for a in range(0,end,8):
        b=min(end,a+8)
        x=clip.batch(a,b,'cpu')
        result=net(x,memory)
        memory=result['memory']
        times=[row['sim_time_s'] for row in clip.rows[a:b]]
        maps={k:v.update(net,x,result,a,times)[1] for k,v in modes.items()}
        for j in range(b-a):
            rows.append(dict(index=a+j,feature={k:v[j] for k,v in maps.items()},frame=clip.rows[a+j]['frame']))
    poses=[json.loads(line) for line in (clip.folder/'samples.jsonl').read_text().splitlines()[:end]]
    sensor_motion(poses)
    score=defaultdict(Counter)
    for r in rows:
        check_motion(r,score)
    trajectory(poses,rows,score,defaultdict(list),e['tag'])
    return step,e['tag'],score


if __name__=='__main__':
    train,_=splits()
    total=defaultdict(Counter)
    with ProcessPoolExecutor(4) as pool:
        for step,tag,stats in pool.map(sample,train[::max(1,len(train)//4)][:4]):
            print('pilot',tag,step,flush=True)
            for k,v in stats.items():
                total[k].update(v)
    for k,v in total.items():
        if v['samples']:
            print(k,v['samples'],round(100*v['meters']/v['samples'],3),round(v['deg']/v['samples'],4))
        elif v['frames']:
            print(k,v['frames'],v['used'],v['closer'],v['farther'])
