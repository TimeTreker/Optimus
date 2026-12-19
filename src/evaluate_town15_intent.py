"""Frozen native epoch 1. Reuse the exact same published memory for both goals."""
import argparse
from pathlib import Path
import time
import numpy as np
import torch
import cv2

from acs_native import NativeACS
from acs_native_stream import Clip
from acs_native_data import ROOT, read, digest, save
from audit_town15_intent import paired
from town15_intent import PROTOCOL

OUT = ROOT/'nav-v1'
WEB = ROOT/'web/nav-v1'


def interrupt():
    if (ROOT/'yield-request').exists():
        raise SystemExit(75)


def image_grid(heat, stamp, steps):
    result = []
    for field, s, f in zip(heat, stamp, steps):
        known = s >= 0
        lo, hi = np.percentile(field[known], [5,95]) if known.any() else (0.,1.)
        age = (f.deadline-s)/1.2e6
        channels = [(field-lo)/max(hi-lo,1.e-5),age]
        result.append(np.stack([np.where(known,1+np.rint(254*np.clip(v,0,1)),0)
                                .reshape(200,100)[::-1,::-1] for v in channels]))
    return np.asarray(result, dtype='u1')


@torch.inference_mode()
def evaluate(net, e, device, smoke):
    old, new = paired(e)
    clip = Clip(e,0)
    actual = np.asarray([r.goal for r in clip.steps])
    assert np.array_equal(actual,old) or np.array_equal(actual,new)
    for f,g in zip(clip.steps,new,strict=True):
        f.goal = tuple(g)
    state = None
    parts = []
    for a,b,(raw,_,y,ok) in clip.batches(n=10,learn=False):
        interrupt()
        steps = raw[0]
        with torch.autocast(device,dtype=torch.bfloat16):
            out = net(raw,state)
            state = out['state']
            X = out['feature']
            ages = torch.stack([net.writer.ages(f.deadline,s) for f,s in zip(steps,out['stamp'])])
            ego = X.new_tensor([f.ego for f in steps])
            before = net.planner(X,ages,net.writer.pos,ego,X.new_tensor(old[a:b]))
            before = before * out['available'][:,None,None]
        speed = torch.tensor([f.ego[0]*12 for f in steps])
        linear = torch.zeros_like(y)
        linear[:,:,0] = speed[:,None]*torch.arange(.5,3.1,.5)
        grids = image_grid(X.var(2).sqrt().cpu().numpy(),out['stamp'].amax(2).cpu().numpy(),steps)
        pred = torch.stack([before.cpu(),out['xy'].cpu(),linear],1)
        assert torch.isfinite(pred).all()
        parts.append(dict(frame=np.array([f.frame for f in steps]),speed=speed.numpy(),
                          cap=np.array([f.cap for f in steps]),active=out['available'].cpu().numpy(),
                          mask=ok.numpy(), target=y.numpy(), pred=pred.numpy(), grids=grids,
                          old=old[a:b], new=new[a:b]))
        del X, out, ages
        if smoke:
            break
    return {k:np.concatenate([x[k] for x in parts]) for k in parts[0]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2 if args.device=='cuda' else 12)
    interrupt()
    if args.device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.09)
        assert torch.cuda.mem_get_info()[0]>4600*2**20
    m = read(ROOT/'manifest.json')
    assert m['locked']==6 and len(m['dev'])==43 and sum(e['n'] for e in m['dev'])==9598
    path = OUT/'epoch-001.pt'
    sha = digest(path.read_bytes())
    checkpoint = torch.load(path,weights_only=True,map_location='cpu')
    ref = checkpoint['stats']
    assert ref['epoch']==1 and ref['n']==9598 and ref['complete']==8265
    assert ref==read(OUT/'original-epoch-001.json')['dev']
    net = NativeACS()
    net.load_state_dict(checkpoint['model'])
    net.eval().to(args.device)
    start = time.monotonic()
    done = []
    count = 0
    for e in m['dev']:
        interrupt()
        file = OUT/(e['tag']+'.npz')
        if file.exists() and not args.smoke:
            with np.load(file,allow_pickle=False) as z:
                assert z['sha']==sha and z['route']==e['sha'] and z['protocol']==PROTOCOL
                assert len(z['frame'])==e['n']
        else:
            data = evaluate(net,e,args.device,args.smoke)
            if args.smoke:
                print('10-frame check',data['frame'].shape,
                      np.linalg.norm(data['pred']-data['target'][:,None],axis=-1).mean((0,2)),
                      'MiB', torch.cuda.max_memory_reserved()/2**20 if args.device=='cuda' else 0)
                return
            assert len(data['frame'])==e['n']
            tmp = file.with_suffix('.writing')
            with tmp.open('wb') as f:
                np.savez(f,**data,sha=sha,route=e['sha'],protocol=PROTOCOL)
            tmp.replace(file)
        count += e['n']
        done.append(e['tag'])
        info = dict(epoch=1,device=args.device,frames=count,clips=len(done),sha=sha,
                    seconds=time.monotonic()-start,protocol=PROTOCOL)
        save(WEB/'progress.json',info)
        print(e['tag'],count,round(info['seconds'],1),flush=True)


if __name__=='__main__':
    main()
