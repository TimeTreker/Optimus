"""Count explicit point lookups outside the original field on a frozen replay.

A missing direct lookup does not rule out convolutional or pooled context.
No reference labels enter the sampler. Window outcomes are joined post hoc.
"""
from collections import Counter,defaultdict
import numpy as np
from metis_extent_raster import CORE,ORIGIN,SHAPE,PITCH
from metis_head_fusion import ROOT as GRAPH
from prepare_metis_extent import ROOT,CACHE,read,atomic_json
from score_metis_v2 import phases


def counts(ids):
    valid=ids>=0
    x,y=np.unravel_index(np.maximum(ids,0)%CORE.size,SHAPE)
    far=valid&~CORE[x,y]
    deep=far&(((x+.5)*PITCH[0]+ORIGIN[0]>=33.)|(np.abs((y+.5)*PITCH[1]+ORIGIN[1])>=21.))
    return dict(frames=1,lanes=len(ids),valid=int(valid.sum()),far=int(far.sum()),deep=int(deep.sum()),
                lanes_far=int(far.any((1,2)).sum()),frames_far=int(far.any()),frames_deep=int(deep.any()),
                anchor_far=int(far[...,0].sum()),prior_far=int(far[...,1].sum()))


def audit(name):
    scores=read(ROOT/'fit'/(name+'.json'))
    windows={(r['clip'],r['at']):r for r in scores['windows']}
    result=defaultdict(Counter)
    for number,clip in enumerate(scores['clips']):
        idx=int(clip['name'].split('-')[1])
        tag=f'{name}-{idx}.npz'
        with np.load(GRAPH/tag) as f:
            rows,offsets=f['counts'],f['offsets']
        with np.load(CACHE/tag) as s:
            assert 'labels' not in s.files and 'y' not in s.files and 'z' not in s.files
            ids=s['ids']
        assert ids.shape==(offsets[-1],12,2)
        for (cut,j,anchor),a,b in zip(rows,offsets[:-1],offsets[1:],strict=True):
            ix=ids[a:b]
            assert (ix//CORE.size<=anchor).all() and anchor<=j
            if cut>0 and j>=cut+20:
                assert ((ix<0)|(ix//CORE.size>=cut+20)).all()
            item=counts(ix)
            if cut==0:
                result['timed'].update(item)
                r=windows[number,j]
                if r['target']:
                    result['timed_hit' if r['hits']['focus'] else 'timed_zero'].update(item)
            else:
                for k in phases(None if cut==-1 else j-cut):
                    result[k].update(item)
    for phase,group in scores['groups'].items():
        assert result[phase]['lanes']==group['focus']['pred']
        assert result[phase]['frames']==group['focus']['frames']
    return result


def connection_changes():
    """Attribute score changes with identical predicted directed edges to geometry."""
    scores=read(ROOT/'fit'/'held.json')
    totals={k:defaultdict(Counter) for k in ('n256','crop','uniform')}

    def compare(phase,row):
        right=row['focus']
        for label,groups in totals.items():
            left=row[label]
            assert left['ids']==right['ids']
            same=left['links']==right['links']
            diff=right['counts'][2]-left['counts'][2]
            groups[phase].update(frames=1,changed_graph=int(not same),net=diff,
                gain=int(diff>0),loss=int(diff<0),changed_score=int(diff!=0),
                fixed_edges_changed=int(same and diff!=0),fixed_edges_net=diff if same else 0)
    for clip in scores['clips']:
        for row in read(ROOT/'viewer'/'full'/(clip['name']+'.json')):
            compare('auto',row)
            if 'sweep' in row:
                compare('timed',row['sweep'])
    for label,groups in totals.items():
        for phase,c in groups.items():
            g=scores['groups'][phase]
            assert c['frames']==g['focus']['frames']
            assert c['net']==g['focus']['true_edges']-g[label]['true_edges']
    return totals


if __name__=='__main__':
    results={name:audit(name) for name in ('held','fresh','old')}
    for k in ('auto','timed','timed_zero','recovery'):
        print(k,dict(results['held'][k]))
    atomic_json(ROOT/'fit'/'lookups.json',results)
    atomic_json(ROOT/'fit'/'edge_changes.json',connection_changes())
