"""Protocol preflight. Does not inspect the new network's independent predictions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import torch,cv2
from evaluate_acs_v131 import read,save,WEB,ROOT,PRIOR,SPLITS,Stream,current_scan,score
from train_acs_v110 import plans

def check(job):
    kind,e,epoch,info=job
    tag=e['tag']
    if kind=='train':
        clip=Stream(e,epoch,supervise=False)
        ref=read(ROOT/'labels'/f'{tag}.json')
        assert ref['sha']==e['sha']
        counts=Counter()
        for f,r in zip(clip.steps,ref['rows'],strict=True):
            assert f.frame==r['frame']
            a=bool(current_scan(f) is not None)
            z=[cell for cell in r['cells'] if cell.get('flat') or cell.get('raised')] if r['valid'] and a else []
            counts.update(frames=1,supervised_frames=int(bool(z)),height_cells=len(z),raised=sum(int(bool(c.get('raised'))) for c in z))
        return info,counts
    clip=Stream(e,0,hold=-1,drop=False,supervise=False)
    assert info['n']==len(clip.steps)
    counts=Counter()
    for f in clip.steps:
        r=read(PRIOR/tag/f'{f.index}.json')
        assert tag==r['tag'] and info['split']==r['split'] and info['path']==str(r['path'])
        assert f.frame==r['frame'] and r['fresh']==bool(current_scan(f) is not None)
        if r['valid']:
            orig=r['scores']['v17']
            r['masks']={'v17':r['masks']['v17']}
            row=score(r)['scores']['v17']
            for k in ('n','hit','occ','fp','bad','raised','raised_hit','raised_bad','long','road_tp','f_hit','f_union'):
                assert row[k]==orig[k],(tag,f.index,k,row[k],orig[k])
            counts.update(row)
    return kind,counts

if __name__=='__main__':
    cv2.setNumThreads(1);torch.set_num_threads(1)
    m,ix,groups,plan=plans()
    entries={e['tag']:e for e in m['dev']+m['train']}
    jobs=[('train',e,ep,'train'+str(g['id'])) for g,seq in zip(groups,plan)
            for pair in seq for _,e,ep,a,b in pair if a==0]
    for name in SPLITS:
        jobs.extend((name,entries[c['tag']],0,c) for c in read(PRIOR/f'{name}.json')['clips'])
    assert len(jobs)==218
    totals={}
    with ProcessPoolExecutor(max_workers=10,mp_context=get_context('fork')) as pool:
        for k,c in pool.map(check,jobs):totals.setdefault(k,Counter()).update(c)
    for name in SPLITS:
        old=read(PRIOR/f'{name}.json')['groups']['all']['v17']
        assert all(totals[name][k]==old[k] for k in ('n','hit','occ','fp','long','raised','raised_hit','raised_bad','bad','road_tp','in_fp'))
    save(WEB/'reference-check.json',totals)
    print('verified',[(k,t.get('n'),t.get('supervised_frames'),t.get('height_cells')) for k,t in totals.items()])
