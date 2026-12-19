"""Integer, simulated transport and publication times for recorded observations.
The sampled capture poses and clocks remain unchanged. No wall-time claims.
"""
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
import random

DEADLINE = 75000
MERGE = 5000
WRITE = 3000
N = 5


@dataclass(frozen=True, order=True)
class Event:
    episode: str
    source: int
    frame: int
    cap: int
    rx: int
    ready: int


@dataclass(frozen=True)
class Publication:
    cutoff: int
    published: int
    events: tuple


def queue(episode, events, *, merge=MERGE, write=WRITE, capacity=32, period=0, phase=0):
    """One writer. A new input cannot join a write already in progress."""
    assert merge>=0 and write>=0 and capacity>0
    rejected = Counter()
    seen = set()
    usable = []
    for e in sorted(events,key=lambda e:(e.ready,e.cap,e.source,e.frame)):
        key = e.episode,e.source,e.frame
        if e.episode!=episode:
            rejected['episode']+=1
        elif not (0<=e.source<N and 0<=e.cap<=e.rx<=e.ready):
            rejected['clock']+=1
        elif key in seen:
            rejected['duplicate']+=1
        else:
            usable.append(e)
            seen.add(key)
    versions = []
    i = busy = 0
    while i<len(usable):
        first = usable[i].ready
        if period:
            t=max(first,busy)
            u = phase + ((t-phase+period-1)//period)*period
        else:
            u = max(first+merge,busy)
        j=i+1
        while j<len(usable) and usable[j].ready<=u:
            j+=1
        left=max(i,j-capacity)
        rejected['overflow']+=left-i
        keep=[]
        for e in usable[left:j]:
            if u-e.cap > (1200000 if e.source==4 else 1000000):
                rejected['expired']+=1
            else:
                keep.append(e)
        if keep:
            busy=u+write
            versions.append(Publication(u,busy,tuple(sorted(keep,key=lambda e:(e.cap,e.source,e.frame)))))
        i=j
    return versions,+rejected


def trace(episode, times, *, mode='async', seed=0):
    """Fixed capture stream with independently reproducible, synthetic delivery."""
    assert mode in ('ideal','async','sync')
    rng=random.Random(episode+'/'+str(seed))
    missing=Counter()
    inputs=[]
    burst=-1
    for i,cap in enumerate(times):
        if i%32==8:
            burst=rng.randrange(N)
        for m in range(N):
            if mode=='ideal':
                inputs.append(Event(episode,m,i,cap,cap,cap))
                continue
            # 2 consecutive missing measurements per 32 frames on one rotating stream.
            if (m==burst and i%32 in (8,9)) or rng.random()<.012:
                missing['drop']+=1
                continue
            transport=rng.randint(1000,4000)
            delay=transport+rng.randint(13000,55000)
            if rng.random()<.065:
                delay=100000+rng.randint(1000,4000)
            inputs.append(Event(episode,m,i,cap,cap+transport,cap+delay))
    kw = {'ideal':dict(merge=0,write=0),'async':{},'sync':dict(period=100000,phase=times[0]+65000)}
    versions,removed=queue(episode,inputs,**kw[mode])
    return versions,missing+removed


@dataclass(frozen=True)
class Frame:
    deadline: int
    now: tuple
    writes: tuple


def replay(times, versions, resets=(), *, lag=DEADLINE):
    """Assign each publication once. Never look at a capture after the read time."""
    frames=[]
    start=j=0
    counts=Counter()
    for i,cap in enumerate(times):
        if i in resets:
            start=i
        d=cap+lag
        live=[False]*N
        writes=[]
        while j<len(versions) and versions[j].published<=d:
            v=versions[j]
            j+=1
            ref=bisect_right(times,v.cutoff,0,i+1)-1
            keep=[]
            for e in v.events:
                assert e.cap==times[e.frame] and e.ready<=v.cutoff<=v.published<=d
                if e.frame<start or ref<start:
                    counts['reset']+=1
                    continue
                if e.frame>ref or e.frame>i:
                    raise ValueError('future capture')
                keep.append(e)
                if e.frame==i:
                    live[e.source]=True
                else:
                    counts['delayed']+=1
            if keep:
                writes.append((ref,Publication(v.cutoff,v.published,tuple(keep))))
        frames.append(Frame(d,tuple(live),tuple(writes)))
    counts['tail']=sum(len(v.events) for v in versions[j:])
    return tuple(frames),+counts


def schedule(clip,mode):
    if not hasattr(clip,'clocks'):
        clip.clocks={}
    if mode not in clip.clocks:
        times=[int(t) for t in clip.times]
        versions,stats=trace(clip.e['sha'],times,mode=mode)
        frames,extra=replay(times,versions,clip.reset,lag=0 if mode=='ideal' else DEADLINE)
        clip.clocks[mode]=frames,stats+extra
    return clip.clocks[mode]
