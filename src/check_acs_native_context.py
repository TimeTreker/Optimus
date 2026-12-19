"""Read-only paired replay of a native checkpoint. Does global context change the output?"""
from collections import Counter
from pathlib import Path
import sys
import cv2
import torch
from acs_native import NativeACS
from acs_native_stream import Clip, N, VIEWS
from acs_native_data import read, save, ROOT
from train_acs_native import prediction_summary, reduce_metrics, amp, VERSION


@torch.no_grad()
def compare(path, n=32):
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    saved=torch.load(path,map_location='cpu',weights_only=True)
    assert saved['arch']==VERSION
    step=saved.get('progress',{}).get('steps',0)
    target=ROOT/'web'/('context-%d.json'%step)
    if target.exists():
        raise FileExistsError(target)
    net=NativeACS().eval()
    net.load_state_dict(saved['model'])
    del saved
    manifest=read(ROOT/'manifest.json')
    clip=Clip(next(e for e in manifest['dev'] if e['tag']=='dev-308'),0)
    assert 0<n<=len(clip.steps)
    writer=net.writer
    encode=net.encode
    write=writer.write
    scene=writer.scene
    counts=Counter()
    calls=Counter()
    numbers=Counter()
    def context(query,image):
        assert query.shape[0]==N
        counts['queries']+=query.shape[0]
        return scene(query,image)
    def observe(old,stamp,w,bank):
        x,t=write(old,stamp,w,bank)
        if writer.all_queries:
            change=t!=stamp
            counts['versions']+=1
            counts['unsupported_changes']+=int(((old!=x).any(1)&~change.any(1)).sum())
            for m in {item.source for item in w.items if item.source<4}:
                calls[VIEWS[m]]+=1
                numbers[VIEWS[m]]+=int(change[:,m].sum())
            counts['images']+=sum(item.source<4 for item in w.items)
        return x,t
    writer.scene=context
    writer.write=observe
    states=[None,None]
    metrics=[Counter(),Counter()]
    deltas=[]
    for a in range(0,n,8):
        raw,_,y,ok=clip.window(a,min(a+8,n),False)
        results=[]
        with amp('cpu'):
            bank=encode(*raw[1:])
            net.encode=lambda *_:bank
            for i in range(2):
                writer.all_queries=(i==0)
                out=net(raw,states[i])
                states[i]=out['state']
                results.append(out)
                metrics[i].update(prediction_summary(out,y,ok))
        full,local=results
        valid=ok.all(1)&full['available']&local['available']
        delta=torch.linalg.vector_norm(full['xy']-local['xy'],dim=2)
        deltas.extend(delta[valid].mean(1).tolist())
        counts['paired']+=int(valid.sum())
        counts['timestamp_diff']+=int((full['stamp']!=local['stamp']).sum())
        print(a+len(y),dict(counts),flush=True)
    assert counts['queries']==N*counts['images'] and counts['unsupported_changes']==0
    result=dict(step=step,tag='dev-308',n=n,counts=dict(counts),all=reduce_metrics(metrics[0]),
                local=reduce_metrics(metrics[1]),mean_writes={k:round(numbers[k]/v,1) for k,v in calls.items()},
                mean_displacement=sum(deltas)/len(deltas) if deltas else None)
    save(target,result)
    print(result)


if __name__=='__main__':
    compare(ROOT/(sys.argv[1] if len(sys.argv)>1 else 'start.pt'))
