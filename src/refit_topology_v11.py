"""V11. A sensor-only, directed-lane refinement candidate for V10, never written to memory."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment
from keyframe_memory import KEYS, project, KeyframeMemory
from temporal_topology import LO, HI, SHIFT_M
from vector_memory import unit

LIMIT = .40
SUPPORT = slice(48,60)
DIM = 88


def align(center, motion):
    x,y,yaw = motion
    c,s = np.cos(yaw),np.sin(yaw)
    return (center-np.array([x,y],np.float32)) @ np.array([[c,-s],[s,c]],np.float32)


def pair_input(q,score,edges,p,previous):
    """q, p are raw centerlines at t and aligned t-k. No target or global coordinate."""
    n = len(q)
    x = np.zeros((n,DIM),np.float32)
    x[:,:24] = (q/[28.,16.]).reshape(n,24)
    x[:,60] = score
    x[:,61:63] = np.stack([edges.sum(1),edges.sum(0)],1).clip(0,3)/3
    if not n or not len(p):
        return x
    direction = unit(q[:,-1]-q[:,0]) @ unit(p[:,-1]-p[:,0]).T
    distance = np.linalg.norm(q[:,None]-p[None],axis=-1)
    mean = distance.mean(-1)
    ends = np.maximum(distance[:,:,0],distance[:,:,-1])
    ok = (direction>.84)&(mean<1.7)&(ends<3.6)
    a,b = linear_sum_assignment(np.where(ok,mean+.12*ends+.9*(1-direction),1000.))
    keep = ok[a,b]
    a,b = a[keep],b[keep]
    if not len(a):
        return x
    hist = p[b]
    h,t,d,cos = project(q[a],hist)
    valid = (cos>.86)&(d<.82)
    valid &= ((valid.sum(1)>=7)&(np.median(d,axis=1)<.5))[:,None]
    j = np.arange(len(a))[:,None]
    foot = hist[j,h]*(1.-t[:,:,None])+hist[j,h+1]*t[:,:,None]
    x[a,24:48] = ((foot-q[a])*valid[:,:,None]).reshape(len(a),24)
    x[a,SUPPORT] = valid
    x[a,63] = previous[b]*valid.any(1)
    x[a,64:] = ((hist-q[a])*valid[:,:,None]).reshape(len(a),24)/2.
    return x


class LaneRefit(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(DIM,96),nn.LayerNorm(96),nn.SiLU(),
                                 nn.Linear(96,64),nn.SiLU(),nn.Linear(64,25))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        y = self.net(x)
        v = y[:,:24].reshape(-1,12,2)
        delta = v * torch.rsqrt(1.+v.square().sum(-1,keepdim=True))*LIMIT
        return delta*x[:,SUPPORT,None],y[:,24]

    @classmethod
    def load(cls,path):
        state = torch.load(path,map_location='cpu',weights_only=True)
        head = cls()
        head.load_state_dict(state['net'])
        return head.eval().requires_grad_(False)


@torch.inference_mode()
def candidates(head, stream, raw):
    """Read only past, fully visible keyframes, already aligned by the frozen V10 survey."""
    survey = stream.memory.survey
    frames = [(t,p,w) for t,_,p,w in survey.frames if .04<survey.clock-t<=.61]
    if not frames or not raw['lanes']:
        return {}
    _,old,cf = min(frames,key=lambda f:abs(survey.clock-f[0]-.4))
    # A current, direct observation is mandatory, with an unoccluded centerline.
    tracks = {l['_slot']:l['id'] for l in stream.memory.tracks.state.lanes if not l['age']}
    lanes = [l for l in raw['lanes'] if l['id'] in tracks]
    if not lanes:
        return {}
    q = np.asarray([l['center'] for l in lanes],'f4')
    ix = np.floor((q-LO)*[64/36,2]).astype(int).clip(0,63)
    clear = ~stream.memory.visible_snapshot[ix[:,:,0],ix[:,:,1]].any(1)
    loc = {v['id']:i for i,v in enumerate(lanes)}
    edges = np.zeros((len(lanes),len(lanes)),bool)
    for e in raw['successors']:
        if e['from'] in loc and e['to'] in loc:
            edges[loc[e['from']],loc[e['to']]]=True
    x = pair_input(q,[l['confidence'] for l in lanes],edges,old[:,0].astype('f4'),cf)
    delta,confidence = head(torch.from_numpy(x))
    target = q+delta.numpy()
    return {tracks[l['id']]:(target[i],x[i,SUPPORT]>0,float(confidence[i].sigmoid()))
            for i,l in enumerate(lanes) if clear[i] and x[i,SUPPORT].any()}


def blend(p,base,proposal,gain=.5):
    """Change only fresh, uncut points supported by both projections. Keep topology, age and scores."""
    if not 0<=gain<=1:
        raise ValueError(gain)
    if not proposal or not gain:
        return base
    seed = {v['id']:v for v in p.graph['lanes']}
    lanes = []
    for lane in base['lanes']:
        uid = lane['id']
        if (uid not in proposal or lane['age'] or 'supported' not in lane
                or lane.get('cut_start') or lane.get('cut_end')):
            lanes.append(lane)
            continue
        target,valid,quality = proposal[uid]
        mask = valid & np.asarray(lane['supported'])
        if not mask.any():
            lanes.append(lane)
            continue
        a = np.asarray([lane[k] for k in KEYS])
        origin = np.asarray(seed[uid]['center'])
        d = target-a[0]
        d *= np.minimum(1.,.36/np.maximum(1.e-6,np.linalg.norm(d,axis=1,keepdims=True)))
        total = a[0]-origin+d*(gain*quality)
        total *= np.minimum(1.,SHIFT_M/np.maximum(1.e-6,np.linalg.norm(total,axis=1,keepdims=True)))
        result = np.where(mask[None,:,None],np.clip(a+(origin+total-a[0])[None],LO,HI),a)
        moved = np.linalg.norm(result[0]-origin,axis=1)
        assert np.isfinite(result).all() and moved.max()<=SHIFT_M+1.e-5
        assert np.array_equal(result[:,~mask],a[:,~mask])
        obj = dict(lane,shift_m=float(moved.mean()),moved=(moved>1.e-7).tolist(),
                   v11_weight=gain*quality, v11_support=mask.tolist())
        obj.update({k:v.tolist() for k,v in zip(KEYS,result)})
        lanes.append(obj)
    return dict(base,lanes=lanes,readout='temporal_refit')


def readout(stream,p,raw,head):
    from gated_recovery import adjust
    pred = stream.model.predict(p)
    v7 = stream.recovery.estimate(p,stream.direct) if stream.reentry.weight else None
    base = adjust(p,pred,stream,v7,stream.net,stream.gate,timing='cautious')
    return base,candidates(head,stream,raw)


class SnapshotMemory(KeyframeMemory):
    def read(self,step,roads,evidence,graph,*,occluded=None):
        prior = super().read(step,roads,evidence,graph,occluded=occluded)
        # The original memory discards its working mask at the end of update().
        self.visible_snapshot = self.mask.copy()
        return prior


def return_gate(stream):
    # Same smooth observation clock used by V10, with no interruption schedule or frame index.
    from gated_recovery import clock_weight
    w = clock_weight(stream)
    return w if w>1.e-8 else 0.


def load_stream(cuts, checkpoint, gain=.5, parent=Path('/v10/calibration'), *, early_only=False):
    from gated_recovery import GatedRecovery
    from train_topology_v10 import BASE,V6,V7,V9,CKPT,digest

    class Stream(GatedRecovery):
        def step(self,step,evidence,graph,*,occluded=None):
            p = self.observe(step,evidence,graph,occluded=occluded)
            base,proposal = readout(self,p,graph,self.refit)
            return blend(p,base,proposal,gain*return_gate(self) if early_only else gain)
    stream = Stream.from_weights(cuts,BASE,V6/'point.pt',V7/'recovery.pt',V9/'precise.pt',
                                 parent/'point.pt',digest(CKPT),timing='cautious')
    stream.memory = SnapshotMemory(cuts,protect_links=True)
    stream.refit = LaneRefit.load(checkpoint)
    return stream
