"""Prove that reusing the sensor pass gives the same result as a full masked forward."""
import torch
import cv2
import json
import numpy as np
from acs_staged import protocol,student,NoTrajectory
from acs_v15 import extend,attach,inputs,WEB
from acs_v15_display import pack,context
from acs_v15_priors import selected
from acs_v12_labels import Stream
from train_acs_v15 import alternate,ARMS,signature


@torch.inference_mode()
def run():
    protocol()
    inputs()
    signature()
    tr,dev,_=selected()
    e=next(e for e in dev if e['tag']=='dev-308')
    net=extend(student(),'cpu')
    net.planner=NoTrajectory()
    net.eval()
    clip=Stream(e,0)
    raw,_,_,_,labels=clip.window(0,3,False)
    attach(e,raw)
    args=[]
    def capture(module,values):
        args[:]=values
    with net.fusion.register_forward_pre_hook(capture):
        main=net(raw,auxiliary=True)
    packed=pack(net,main,labels,raw,clip,True)
    assert packed[0]['prior'] is None and packed[1]['prior']
    json.dumps(packed,allow_nan=False)
    for name,mask in ARMS.items():
        if not mask:
            continue
        result=alternate(net,args,main,mask)
        net.fusion.disabled=mask
        actual=net(raw,auxiliary=True)
        for key in ('feature','surface','flow','chart','forecast','tile','score'):
            torch.testing.assert_close(result[key],actual[key],rtol=0,atol=0)
        print(name,'exact')
        net.fusion.disabled=()


if __name__=='__main__':
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    run()
