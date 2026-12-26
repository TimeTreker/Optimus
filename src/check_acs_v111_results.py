"""Independent mask/CSV and terrain audits for each completed V1.11 group."""
from collections import Counter
from pathlib import Path
import csv
import sys
import numpy as np
import cv2
from check_acs_v110_results import verify
from acs_v111_review import read,save,BASE,WEB,decode
from acs_v110_evidence import RIG,outside_vehicle
from acs_v12_labels import Stream
from audit_acs_v111 import surroundings
from acs_staged import ROOT


def verify_extra(arr,pred,r):
    t=arr.reshape(200,100)
    p=pred.reshape(200,100)
    road=((t&4)!=0)&((t&32)!=0)
    target=(t&3)==2
    raised=(p&3)==2
    assert int((road&target).sum())==r['road_n']
    assert int((road&target&raised).sum())==r['road_hit']
    assert int((road&target&((p&3)==1)).sum())==r['road_bad']
    assert int((road&~target&((t&3)>0)&raised).sum())==r['road_fp']
    contour,_=cv2.findContours(road.astype('u1'),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    edge=(t&8)!=0
    mask=((p&8)!=0)&((t&32)>0)
    match=cv2.distanceTransform((~mask).astype('u1'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)<=1.25
    longest=n=missing=runs=large=0
    for line in contour:
        x,y=line[:,0].T
        if len(x)<2:continue
        n+=int(edge[y,x].sum())
        miss=edge[y,x]&~match[y,x]
        missing+=int(miss.sum())
        s=''.join('1' if a else '0' for a in miss)
        if '0' in s:
            u,v=s.split('0',1)
            s=v+u
        for span in s.split('0'):
            longest=max(longest,len(span))
            if len(span)>=5:
                large+=len(span)
                runs+=1
    assert [n,missing,runs,large,longest]==[r[k] for k in ('samples','gap','runs','long','worst')]


def review(g,thin=False,scaled=False):
    folder=WEB/('scaled4' if scaled else f'thin{g}' if thin else f'trial{g}')
    refs=read(WEB/'reference.json')['rows']
    rows=read(folder/'frames.json')
    assert len(rows)==len(refs)==904
    details={(r['tag'],r['frame']):r for r in read(WEB/'attribution.json')['frames']}
    totals=Counter()
    frames=[]
    audit=[]
    changes=Counter()
    for f,b in zip(rows,refs,strict=True):
        assert all(f[k]==b[k] for k in ('frame','tag','index','valid','fresh'))
        rel=Path(f['tag'])/(str(f['index'])+'.json')
        ref=read(BASE/rel)
        new=read(folder/rel)
        assert new['truth']==ref['truth'] and ref['frame']==new['frame']==f['frame']
        t=decode(new['truth'])
        a=decode(ref['pred'])
        p=decode(new['pred'])
        for x,r in ((a,b),(p,f)):
            verify(t,x,r['counts'])
        if not f['valid']:continue
        m=f['spatial']
        prev=b['spatial']
        verify_extra(t,p,m)
        verify_extra(t,a,prev)
        valid=(t&32)>0
        totals.update(different=int((valid&((p^a)&4>0)).sum()),core=int(valid.sum()))
        assert not (((p^a)&16)>0).any()
        assert not (((a&8)>0)&((p&8)==0)).any()
        assert not (((a&3)==2)&((p&3)!=2)).any()
        prior_worst=totals['worst']
        totals.update(m)
        totals['worst']=max(prior_worst,m['worst'])
        new_hit=((a&3)!=2)&((p&3)==2)
        totals.update(added=int((new_hit&valid&((t&3)==2)).sum()),
                      new_fp=int((new_hit&valid&((t&3)>0)&((t&3)!=2)).sum()),
                      unknown_add=int((new_hit&valid&((t&3)==0)).sum()))
        for cell in details[(f['tag'],f['frame'])]['cells']:
            j=cell['k']
            assert (a[j]&3)==cell['pred']
            k='unverified' if cell['height_local'] is None else ('flat' if cell['flat'] else 'other')
            changes.update({k:1,'bad_old_'+k:int(cell['pred']==1),'bad_new_'+k:int(p[j]&3==1),
                'hit_old_'+k:int(cell['pred']==2),'hit_new_'+k:int(p[j]&3==2)})
        row=dict(tag=f['tag'],frame=f['frame'],delta=m['long']-prev['long'],
            before=prev['long'],after=m['long'],road_hit=m['road_hit'],road_bad=m['road_bad'],
            false_added=(f['counts']['boundarypred']-f['counts']['boundarytp'])-
                        (b['counts']['boundarypred']-b['counts']['boundarytp']))
        frames.append(row)
        new_road_fp=new_hit&valid&((t&3)>0)&((t&3)!=2)&((t&4)>0)
        if new_road_fp.any():
            audit.append((f,np.flatnonzero(new_road_fp)))
    assert len(frames)==900 and totals['different']==0
    summary=read(folder/'complete.json')
    assert all(totals[k]==v for k,v in summary['extra']['overall'].items())
    base=read(BASE/'complete.json')['results']['overall']
    result=summary['results']['overall']
    assert base['all']['hits']+totals['added']==result['all']['hits']
    assert base['all']['fp']+totals['new_fp']==result['all']['fp']
    # Offline, independent terrain check of newly reported on-road positives.
    entries={e['tag']:e for e in read(ROOT/'manifest.json')['dev']}
    clip=None
    for f,ids in audit:
        if clip is None or clip.e['tag']!=f['tag']:clip=Stream(entries[f['tag']],0)
        i=f['index']
        y=clip.supervision
        raw=outside_vehicle(np.load(y.files[i],allow_pickle=False)).copy()
        raw[:,:3]+=np.asarray(RIG['lidar']['mount']['xyz_m'],'f4')
        rt=y.transform[i,0]
        rc=np.floor((raw[:,:2]@rt[:2]+rt[2]+20.)/.4).astype(int)
        pos=np.where(((rc>=0)&(rc<[200,100])).all(1),rc[:,0]*100+rc[:,1],-1)
        for j in ids:
            h=surroundings(raw,pos==j)['height_local'] if (pos==j).any() else None
            changes.update({'fp_unverified' if h is None else 'fp_flat' if abs(h)<=.12 else 'fp_raised' if h>=.30 else 'fp_other':1})
    better=sum(r['delta']<0 for r in frames)
    worse=sum(r['delta']>0 for r in frames)
    data=dict(different=totals['different'],counts=dict(totals),changes=dict(changes),better=better,worse=worse,
        fix=min(frames,key=lambda v:v['delta']),harm=max(frames,key=lambda v:v['false_added']),
        note=f"长缺口缩短 {better} 帧，增加 {worse} 帧。原始路内占用标签新增命中 {totals['road_hit']-137} 格，新增误报 {totals['road_fp']-316} 格。现有回放不能证明真实路内障碍物召回。")
    save(WEB/('calibrated.json' if scaled else f'limited{g}.json' if thin else f'verified{g}.json'),data)
    print(g,dict(totals),dict(changes),data['fix'],data['harm'],flush=True)


def export():
    csvfile=WEB/'metrics.csv'
    with csvfile.with_suffix('.part').open('w') as fp:
        writer=csv.writer(fp)
        writer.writerow(['model','route','frame','lidar_arrived','road_gt_m2','road_intersection_m2','road_union_m2',
            'road_occupied','road_hits','road_as_free','road_fp','occupied','hits','fp','as_free',
            'edge_tp','edge_union','edge_samples','edge_gap','edge_long_gap','longest_run'])
        for k in range(10 if (WEB/'scaled4/complete.json').exists() else 9):
            rows=read(WEB/'scaled4/frames.json') if k==9 else (read(WEB/f'thin{k-4}/frames.json') if k>4 else read(WEB/f'trial{k}/frames.json')) if k else read(WEB/'reference.json')['rows']
            for f in rows:
                if not f['valid']:continue
                a,b=f['counts'],f['spatial']
                writer.writerow(['V1.11-scaled' if k==9 else f'V1.11-thin-g{k-4}' if k>4 else f'V1.11-g{k}' if k else 'V1.10-locked',f['tag'],f['frame'],int(f['fresh']),
                    *[round(.16*a['road'+name],2) for name in ('gt','tp','union')],
                    *[b['road_'+name] for name in ('n','hit','bad','fp')],
                    a['alloccupiedgt'],a['alloccupiedtp'],a['c12']+a['c32'],a['allfalse_free'],a['boundarytp'],a['boundaryunion'],
                    *[b[name] for name in ('samples','gap','long','worst')]])
    csvfile.with_suffix('.part').replace(csvfile)


if __name__=='__main__':
    cv2.setNumThreads(1)
    g=int(sys.argv[1])
    if g==5:
        review(4,scaled=True)
        export()
        raise SystemExit(0)
    from acs_v111_rim import score
    if not (WEB/f'thin{g}/complete.json').exists():score(g)
    review(g)
    review(g,True)
    if g==4:export()
