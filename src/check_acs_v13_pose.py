"""Small offline one-step pose diagnostic. All reference poses are read after inference."""
import argparse
from collections import Counter
from copy import copy
import math
import numpy as np
import torch

from acs_native_data import load, times_of
from acs_native_stream import relative
from acs_v12_labels import Stream
from acs_v13 import ACS13
from acs_v13_pose import ACS13Pose, _capture
from cache_acs_v13 import OUT, CHECKPOINT, entries, atomic

OFFSETS = {'nominal':(0.,0.,0.),'left':(0.,.2,0.),'right':(0.,-.2,0.),
           'forward':(.2,0.,0.),'back':(-.2,0.,0.),'ccw':(0.,0.,.01),'cw':(0.,0.,-.01)}


def shift(pose,d):
    x,y,a=pose
    u,v,b=d
    c,s=math.cos(a),math.sin(a)
    return (x+c*u-s*v,y+s*u+c*v,a+b)


@torch.inference_mode()
def infer(model,entry,paired):
    clip=Stream(entry,0,supervise=False,hold=-1,drop=False)
    state=previous_view=None
    results=[]
    anchor=0
    for lo,hi,pack in clip.batches(n=4,learn=False):
        if lo>=16:
            break
        raw=pack[0]
        trace={}
        with torch.autocast('cpu',dtype=torch.bfloat16):
            token=_capture.set(trace)
            try:
                state=ACS13.forward(model,raw,state)['state']
            finally:
                _capture.reset(token)
            for step in raw[0]:
                if step.reset:
                    anchor=step.index
                    previous_view=model.independent_observation(step,trace) if paired else None
                    continue
                if step.index>=16:
                    break
                if paired:
                    # Replace only the frozen reference in the diagnostic. Preserve the
                    # native recurrent state, published versions, and current readout.
                    candidate=model.independent_observation(step,trace)
                    if step.writes:
                        key=id(step.writes[0])
                        trace[key]=(previous_view,trace[key][1])
                    previous_view=candidate
                row=dict(anchor=int(anchor),deadline=int(step.deadline),frame=int(step.frame),samples={})
                for name,d in OFFSETS.items():
                    # Only the read pose changes. No correction is applied to later reads.
                    read=copy(step)
                    read.pose=shift(step.pose,d)
                    p=model.propose(step,read,trace)
                    row['samples'][name]=dict(input_pose=read.pose,**p)
                results.append(row)
    return results


def score(entry,rows):
    raw,_=load(entry)
    t=times_of(raw)
    position=np.array([f['label_pose']['xyz_m'][:2] for f in raw])
    yaw=np.unwrap([f['label_pose']['yaw_rad'] for f in raw])
    p=np.stack([position[:,0],-position[:,1],-yaw],1)
    for row in rows:
        at=row['deadline']
        assert t[0]<=at<t[-1]
        target=tuple(float(np.interp(at,t,channel)) for channel in p.T)
        truth=relative(p[row['anchor']],target)
        def error(x):
            a,b,h=relative(truth,x)
            return [math.hypot(a,b),math.degrees(abs(math.atan2(math.sin(h),math.cos(h))))]
        for rec in row['samples'].values():
            predicted=rec['input_pose']
            corrected=shift(predicted,rec['delta']) if rec['valid'] else predicted
            rec.update(before=error(predicted),after=error(corrected))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--paired',action='store_true')
    paired=ap.parse_args().paired
    path=OUT/('pose-paired.json' if paired else 'pose-diagnostic.json')
    if path.exists():
        raise FileExistsError('pose diagnostic already present')
    torch.manual_seed(13)
    torch.set_num_threads(2)
    model=ACS13Pose().eval()
    model.load_trunk(torch.load(CHECKPOINT,map_location='cpu',weights_only=False)['model'])
    # Use manifest order and fixed prefixes, independent of errors or proposal availability.
    selected=[entries()[i] for i in (0,1,5,6)]
    clips={}
    for e in selected:
        clips[e['tag']]=infer(model,e,paired)
        print('predicted',e['tag'],len(clips[e['tag']]))
    for e in selected:
        score(e,clips[e['tag']])
    summary={}
    for name in OFFSETS:
        cases=[r['samples'][name] for clip in clips.values() for r in clip]
        before,after=[np.array([c[k] for c in cases]) for k in ('before','after')]
        gain=before-after
        summary[name]=dict(n=len(cases),status=dict(Counter(c['reason'] for c in cases)),
                           before_m_deg=before.mean(0).tolist(),after_m_deg=after.mean(0).tolist(),
                           improved=(gain>1.e-6).sum(0).tolist(),worse=(gain< -1.e-6).sum(0).tolist(),
                           worse_over_5cm=int((gain[:,0]<-.05).sum()))
        print(name,summary[name])
    atomic(path,dict(paired=paired,summary=summary,clips=clips,offsets_m_rad=OFFSETS))


if __name__=='__main__':
    main()
