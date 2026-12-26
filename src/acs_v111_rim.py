"""Physical width guard. Only predictions are read to choose additions."""
import cv2
import numpy as np


def inner_rim(road):
    mask=road.reshape(200,100).astype('u1')
    inner=cv2.erode(mask,cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)),borderType=cv2.BORDER_REPLICATE)
    return (mask!=inner).reshape(-1)


def narrow(base,proposal):
    # The old boundary is always retained. New pixels must touch the predicted
    # road/non-road transition and be on its inner side. No GT or ROI mask here.
    area=proposal.copy()
    area[:,1]=base[:,1]|(proposal[:,1]&inner_rim(base[:,0]))
    return area


def score(g):
    from acs_v111_review import BASE,decode,WEB,read,save,extra
    from acs_v110_review import native_metrics,summarize,png
    from check_acs_v110_results import verify
    from collections import Counter
    from pathlib import Path
    import time
    base=read(WEB/'reference.json')['rows']
    trial=WEB/f'trial{g}'
    folder=WEB/f'thin{g}'
    assert not (folder/'complete.json').exists()
    rows=[]
    totals={}
    parts={}
    longest={}
    for f,v in zip(base,read(trial/'frames.json'),strict=True):
        assert (f['frame'],f['tag'])==(v['frame'],v['tag'])
        path=Path(f['tag'])/f"{f['index']}.json"
        old=read(BASE/path)
        prop=read(trial/path)
        assert old['truth']==prop['truth'] and old['frame']==prop['frame']
        a=decode(old['pred'])
        b=decode(prop['pred'])
        t=decode(prop['truth'])
        def masks(x):
            return np.stack([(x&k)>0 for k in (4,8,16)],1)
        chart=narrow(masks(a),masks(b))
        p=(b&np.uint8(247))|(8*chart[:,1].astype('u1'))
        assert not ((a^p)&20).any() and not ((p^b)&3).any()
        assert not (((a&8)>0)&((p&8)==0)).any()
        assert not (((p&8)>0)&((b&8)==0)).any()
        counts={}
        spatial={}
        if v['valid']:
            y=np.column_stack([(t&32)>0,masks(t)])
            counts=native_metrics(chart,p&3,y,t&3)
            spatial=extra(t,p)
            for k in ('overall',v['tag'],'lidar' if v['fresh'] else 'late'):
                totals.setdefault(k,Counter()).update(counts)
                parts.setdefault(k,Counter()).update(spatial)
                longest[k]=max(longest.get(k,0),spatial['worst'])
        verify(t,p,counts)
        rows.append(dict(v,counts=dict(counts),spatial=dict(spatial)))
        (folder/f['tag']).mkdir(parents=True,exist_ok=True)
        save(folder/path,dict(prop,pred=png(p)))
    for k in parts:parts[k]['worst']=longest[k]
    results={k:summarize(v) for k,v in totals.items()}
    assert len(rows)==904 and results['overall']['n']==900
    assert results['overall']['all']==read(trial/'complete.json')['results']['overall']['all']
    save(folder/'frames.json',rows)
    save(folder/'complete.json',dict(name=f'thin{g}',group=g,time=time.time(),extra=parts,results=results))
    t=results['overall']
    print('THIN',g,t['road'],t['boundary'],t['boundary_precision'],t['boundary_coverage'],parts['overall'],flush=True)


if __name__=='__main__':
    import sys
    score(int(sys.argv[1]))
