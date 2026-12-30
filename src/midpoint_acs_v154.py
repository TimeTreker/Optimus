"""Isolated CPU intermediate checkpoint audit. Does not select or modify weights."""
import time
import cv2
import torch
from data_acs_v154 import OUT, OLD, WEB, read, clips, burst
from train_acs_v154 import network, pair_report, atomic


@torch.inference_mode()
def compare():
    cv2.setNumThreads(1)
    torch.set_num_threads(10)
    models=[network('cpu',path=path).eval() for path in (OLD/'model.pt',OUT/'warm.pt')]
    scores={}
    cases={}
    start=time.monotonic()
    for c in clips('rgb','hold'):
        raw,y,v=burst(c,0,6)
        predictions=[]
        for net in models:
            with torch.autocast('cpu',dtype=torch.bfloat16):
                o=net(raw)
                predictions.append(o['xy'].float())
                ego=o['ego'].float()
                del o
        key=c.stats['variant']
        cases.setdefault(key,[]).append((*predictions,y,v,ego))
        a,b,t,valid,e=(torch.cat(z) for z in zip(*cases[key]))
        scores[key]=dict(v153=pair_report(a,t,valid,e),warm=pair_report(b,t,valid,e))
        scores['elapsed']=time.monotonic()-start
        print(c.e['tag'],key,scores[key]['v153']['ade'],scores[key]['warm']['ade'],scores['elapsed'])
        atomic(WEB/'midpoint.json',scores)


if __name__=='__main__':
    compare()
