"""Causal image/LiDAR feature map registration. No SD, GNSS or labels here."""
from collections import deque
import numpy as np
import cv2
from topology_location import rot, wrap

PITCH = np.array([36/32,1.])
X,Y = np.meshgrid(np.arange(32),np.arange(32),indexing='ij')
LOC = np.stack([X,Y],-1)
PLANE = (LOC+.5)*PITCH-[8,16]
CHECK = ((X//4+2*(Y//4))%3)==0


def features(observation, alpha):
    """Undo the per-cell write budget. Never take the stored innovation or future map."""
    assert observation.shape==(21,32,32) and alpha.shape==(32,32)
    valid = alpha>.045
    x = np.moveaxis(observation.astype('f4'),0,-1)/np.maximum(alpha[...,None],.045)
    valid &= (x[:,:,17:20].max(2)<.1)
    # Image descriptors and sparse low-return/intensity channels are scaled separately.
    image = x[:,:,:16]
    image = image/(np.sqrt((image**2).mean(2,keepdims=True))+.15)
    f = np.concatenate((image, x[:,:,[16,20]]*1.5),2)
    mask = cv2.GaussianBlur(valid.astype('f4'),(3,3),.65)
    z = cv2.GaussianBlur(f*valid[:,:,None],(3,3),.65)/np.maximum(.15,mask[:,:,None])
    return z.astype('f4'),valid


def remap(x, grid):
    return cv2.remap(x,grid[...,::-1].astype('f4'),None,cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)


def register(old, current, relative):
    """Independent spatial blocks fit and verify a single metric translation."""
    ref, known = old
    z, valid = current
    transform = rot(relative[2])
    grid = (PLANE@transform.T+relative[:2]+[8,16])/PITCH-.5
    mask = valid & (remap(known.astype('f4'),grid)>.94)
    mask &= ((grid>1)&(grid<30)).all(2)
    train, test = mask&~CHECK, mask&CHECK
    if train.sum()<72 or test.sum()<30:
        return None
    pred = remap(ref,grid)
    gx,gy = np.gradient(pred,axis=(0,1))
    residual = z-pred
    def solve(use):
        # The offset is in the current ego frame.
        j = np.stack([gx[use]/PITCH[0],gy[use]],-1)
        b = residual[use]
        w = 1./np.sqrt(.02+(b*b).mean(1))
        a = (w[:,None,None]*j).reshape(-1,2)
        h = a.T@j.reshape(-1,2)
        eig = np.linalg.eigvalsh(h)
        if eig[0]<.8 or eig[1]>35*eig[0]:
            return None
        return np.linalg.solve(h+np.eye(2)*(.12*eig[1]),a.T@b.ravel())
    delta, check = solve(train),solve(test)
    if delta is None or check is None or np.linalg.norm(delta-check)>.35:
        return None
    if np.linalg.norm(delta)>.50:
        return None
    step = .65*delta
    updated = remap(ref,grid+(step@transform.T)/PITCH)
    def loss(y,sel):
        return float(np.mean(np.sqrt(.0005+np.mean(np.square(z[sel]-y[sel]),axis=-1))))
    before, after = loss(pred,test),loss(updated,test)
    gain = (before-after)/max(before,.0001)
    # Never apply a fit that hurts held-out blocks. Still report an aligned zero residual.
    if gain<.002 or loss(updated,train)>=loss(pred,train):
        step = np.zeros(2)
    return step, gain, float(before), int(mask.sum())


class FeatureMemory:
    def __init__(self):
        self.bank = deque(maxlen=13)
        self.local = np.zeros(3)
        self.mission = self.last = None

    def update(self, msg, obs, alpha):
        t,mission=msg['sim_time_s'],msg['mission_id']
        dt,x,y,da=msg['step']
        if self.mission==mission and (t<=self.last[0] or msg['frame']<=self.last[1]):
            raise ValueError('unordered feature stream')
        if (self.mission!=mission or abs(t-self.last[0]-dt)>.02 or not 0<dt<=.35
                or abs(da)>.6 or np.hypot(x,y)>6):
            self.bank.clear()
            self.local=np.zeros(3)
        else:
            self.local[:2] += rot(self.local[2]) @ [x,y]
            self.local[2]=wrap(self.local[2]+da)
        self.last=t,msg['frame']
        self.mission=mission
        now = features(obs,alpha)
        matches = []
        for lag in (3,7,12):
            if lag>len(self.bank):
                continue
            stamp,index,prev,f = self.bank[-lag]
            if not .08<t-stamp<=1.35:
                continue
            delta = rot(prev[2]).T@(self.local[:2]-prev[:2])
            yaw = wrap(self.local[2]-prev[2])
            match = register(f,now,(*delta,yaw))
            if match is None:
                continue
            step, gain, before, cells = match
            matches.append(dict(frame=index,lag=lag,dt=t-stamp,odom=delta.round(6).tolist(),
                                dyaw=yaw,delta=step.round(6).tolist(),gain=round(gain,5),
                                residual=round(before,5),cells=cells))
        # Read-before-write and use only independent sensor descriptors.
        self.bank.append((t,msg['frame'],self.local.copy(),now))
        return matches
