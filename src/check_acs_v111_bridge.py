"""Independent CPU ablation on unchanged output masks. Labels only enter after prediction."""
from pathlib import Path
from collections import Counter,defaultdict
import torch
import cv2
import numpy as np
from acs_v111_bridge import Bridge
from acs_v111_review import WEB,ROOT,Stream,save,read,extra,decode
from acs_v110_review import native_metrics,summarize,png
from acs_v110_evidence import current_scan,native,outside_vehicle,RIG
from check_acs_v110_results import verify


def run(train):
    m=read(ROOT/'manifest.json')
    src=WEB/'training_replay'/'new' if train else WEB/'scaled4'
    dst=src.parent/('memory' if train else 'memory4')
    assert not (dst/'complete.json').exists()
    seq=read(src/'frames.json')
    entries={e['tag']:e for e in m['train' if train else 'dev']}
    examples={}
    if train:
        cases=read(src.parent/'summary.json')
        examples={(v['tag'],v['frame']):v for v in cases['examples']}
    rows=[]
    totals,metrics,ext=defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    longest=Counter()
    clip=None
    for r in seq:
        i,tag=r['index'],r['tag']
        if clip is None or tag!=clip.e['tag']:
            clip=Stream(entries[tag],0,hold=-1,drop=False)
            bridge=Bridge()
        f=clip.steps[i]
        assert f.frame==r['frame'] and bool(current_scan(f))==r['fresh']
        path=Path(tag)/f'{i}.json'
        v=read(src/path)
        old=decode(v['pred'])
        x=None
        if current_scan(f) is not None:
            raw=outside_vehicle(np.load(Path(clip.e['folder'])/clip.files[i]['lidar'],allow_pickle=False)).copy()
            raw[:,:3]+=np.asarray(RIG['lidar']['mount']['xyz_m'],'f4')
            _,x,_=native(raw)
        # Only current predicted road, emitted surface and accepted sensor events.
        state,info=bridge.update(f,x,(old&4)!=0,old&3)
        p=(old&252)|state
        if info is not None:
            assert not r['fresh'] and info['source']<r['frame']
        else:assert np.array_equal(p,old)
        assert not (((old&3)==2)&((p&3)!=2)).any() and not ((p^old)&60).any()
        # Independent checks from here on.
        t=decode(v['truth'])
        c,d={},{}
        if r['valid']:
            masks=lambda arr:np.stack([(arr&k)>0 for k in (4,8,16)],1)
            core=(t&32)>0
            label=np.column_stack([core,masks(t)])
            c=native_metrics(masks(p),state,label,t&3)
            d=extra(t,p)
            assert d['long']==r['spatial']['long']
            for k in ('overall',tag,'lidar' if r['fresh'] else 'late'):
                metrics[k].update(c)
                ext[k].update(d)
                longest[k]=max(longest[k],d['worst'])
                totals[k].update(road_fp_old=r['spatial']['road_fp'],road_fp_new=d['road_fp'],
                        old_total_bad=r['spatial']['road_bad'],new_total_bad=d['road_bad'],
                        added=int((core&(p!=old)).sum()),unknown=int((core&(p!=old)&((t&3)==0)).sum()))
            if (tag,f.frame) in examples:
                case=examples[tag,f.frame]
                for e in case['cells']:
                    k=e['k']
                    assert e['after']==(old[k]&3)
                    e['memory']=int(state[k])
                case['memory_hit']=sum(v['memory']==2 for v in case['cells'])
                case['memory_bad']=sum(v['memory']==1 for v in case['cells'])
                case['gain']=case['memory_hit']-case['new_hit']
                for k in ('overall',tag,'lidar' if r['fresh'] else 'late'):
                    totals[k].update(n=case['n'],before=case['new_hit'],hits=case['memory_hit'],
                                    before_bad=case['new_bad'],bad=case['memory_bad'])
        verify(t,p,c)
        rows.append(dict(r,counts=dict(c),spatial=dict(d),history=info))
        (dst/tag).mkdir(exist_ok=True,parents=True)
        save(dst/path,dict(v,pred=png(p)))
    for k,v in longest.items():ext[k]['worst']=v
    values={k:summarize(v) for k,v in metrics.items()}
    assert values['overall']['road']==read(src/'complete.json')['results']['overall']['road']
    assert len(rows)==(3401 if train else 904)
    if train:
        assert totals['overall']['n']==1036 and totals['late']['before_bad']==18
        save(dst/'examples.json',list(examples.values()))
    save(dst/'frames.json',rows)
    save(dst/'complete.json',dict(extra=ext,results=values,bridge=totals))
    print('train' if train else 'dev',dict(totals['overall']),dict(totals['late']),values['overall']['all'],flush=True)


def tests():
    from types import SimpleNamespace
    def frame(i,scan=False,reset=False):
        cap=i*100000
        f=SimpleNamespace(frame=i,index=i,cap=cap,deadline=cap+75000,pose=(i*.4,0,0),reset=reset,writes=[])
        if scan:
            e=SimpleNamespace(source=4,index=i,cap=cap,pose=f.pose)
            f.writes=[SimpleNamespace(items=[e],cutoff=cap+100,published=cap+200)]
        return f
    xyz=np.array([[x,y,0.] for x in np.arange(3.,7.,.25) for y in np.arange(-2,2.,.25)])
    xyz=np.vstack([xyz,[[5.1,.1,.65],[5.1,.15,.60]]])
    pts=torch.as_tensor(xyz/[60.,20.,3.])
    mask=np.ones(20000,bool)
    free=np.ones(20000,'u1')
    bridge=Bridge()
    assert bridge.update(frame(0,True,True),pts,mask,free)[1] is None
    out,log=bridge.update(frame(1),None,mask,free)
    assert log['added']==[61*100+50] and out[6150]==2
    assert bridge.update(frame(2),None,mask,free)[1] is None
    bridge.update(frame(3,True),pts,mask,free)
    assert bridge.update(frame(4,False,True),None,mask,free)[1] is None
    bridge.update(frame(5,True),pts,mask,free)
    assert bridge.update(frame(7),None,mask,free)[1] is None
    bridge.update(frame(8,True),pts,mask,free)
    assert bridge.update(frame(9,True),pts,mask,free)[1] is None
    print('PASS one scan time gate, compensation, reset, consecutive absence',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    tests()
    run(False)
    run(True)
