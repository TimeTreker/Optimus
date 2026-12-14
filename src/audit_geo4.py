"""Paired V3/V4 comparison, including the curve fit and selection separately."""
import copy
from geometry_v3 import *
from audit_geo3 import pack
from keyframe_memory import KeyframeMemory
V3=Path('/v3')
PROTECTED='protected' in sys.argv
AUTO=PROTECTED or 'automatic' in sys.argv or '--auto' in sys.argv
NAMES=['protected'] if PROTECTED else ['v3','fit','filter','v4']

def arms(m):
    ids={l['id'] for l in m.topology['lanes']}
    before=m.before
    filtered=dict(before,lanes=[l for l in before['lanes'] if l['id'] in ids],successors=m.topology['successors'])
    return (before,m.fitted,filtered,m.topology)

def measure(g,y):
    tracker=LaneGraphMetrics()
    tracker.update(g,y)
    cnt=tracker.count
    cnt['fragments']+=len(g.get('fragments',[]))
    pred=points(g);truth=y['center'].numpy()
    d=dist(pred,truth)
    r,k=assignment(d)
    cnt['half']+=int((d[r,k]<=.5).sum())
    if len(r):
        for side in ('left','right'):
            p=np.asarray([l[side] for l in g['lanes']])[r]
            cnt['side_sum']+=float(np.linalg.norm(p-y[side].numpy()[k],axis=-1).sum())
            cnt['side_pts']+=12*len(r)
    if 'chains' in g:
        match={g['lanes'][idx]['id']:j for idx,j in zip(r,k)}
        cnt['fit']+=sum(l['keys']>=2 for l in g['lanes'])
        cnt['extended']+=sum(l['added_m']>0 for l in g['lanes']+g['fragments'])
        cnt['chains']+=len(g['chains'])
        cnt['frames_with_chain']+=bool(g['chains'])
        for chain in g['chains']:
            for i,j in zip(chain['ids'],chain['ids'][1:]):
                cnt['joints']+=1
                if i in match and j in match:
                    a,b=match[i],match[j]
                    if bool(y['known'][a,b]):
                        cnt['verified' if bool(y['edges'][a,b]) else 'wrong']+=1
                        continue
                cnt['uncertain']+=1
    return cnt

def extra(g,y):
    a=pack(g,y)
    for v,l in zip(a['lanes'],g['lanes']):
        v.update(nk=l['keys'],fit=round(l['fit_m'],3),extend=round(l['added_m'],2))
    a['chains']=[dict(ids=z['ids'],p=np.rint(np.asarray(z['center'])*100).astype(int).tolist(),
                       votes=[e['votes'] for e in z['joins']]) for z in g['chains']]
    a['ext']=[np.rint(np.asarray(l['center'])*100).astype(int).tolist() for l in g['fragments'] if l['added_m']>0]
    return a

def auto_frame(m,y):
    prev=pack(m.before,y)
    now=extra(m.topology,y)
    fit=pack(m.fitted,y)
    for item,lane in zip(fit['lanes'],m.fitted['lanes']):
        item.update(nk=lane['keys'],fit=round(lane['fit_m'],3),extend=round(lane['added_m'],2))
    ids={v['id']:v['ref'] for v in now['lanes']}
    for chain in now['chains']:
        chain['matches']=[]
        for a,z in zip(chain['ids'],chain['ids'][1:]):
            x,b=ids[a],ids[z]
            known=min(x,b)>=0 and bool(y['known'][x,b])
            chain['matches'].append(bool(y['edges'][x,b]) if known else None)
    return dict(prev=prev,now=now,fit=fit,blocked=False)

def one(c):
    raw,steps=data(c)
    m=KeyframeMemory(b.meta['cuts'],protect_links=PROTECTED)
    if not AUTO:
        with gzip.open(V3/f'stable-{c:02d}.gz','rt') as f:previous=json.load(f)
    totals={};records=[]
    def observe(group,outputs,y):
        for name,g in zip(NAMES,outputs):
            counts=measure(g,y)
            totals.setdefault((group,name),Counter()).update(counts)
    for j,(_,graph) in enumerate(raw):
        i=c*100+j;step=steps[j]
        if AUTO:
            field=src.evidence[i].astype('f4')
            p=m.read(step,[],field,graph)
            m.update(p,[],graph)
            y=b.data.references(i)[1]
            if PROTECTED:
                assert len(m.topology['successors'])==len(m.before['successors'])
                observe('automatic',[m.topology],y)
                records.append(extra(m.topology,y))
            else:
                observe('automatic',arms(m),y)
                records.append(auto_frame(m,y))
            continue
        if j in (30,60):
            branch=copy.deepcopy(m)
            start=j
        apply(m,step,graph,i,False)
        d=j-start if j>=30 else -1
        blocked=0<=d<20
        test=m
        if 0<=d<26:
            test=branch
            apply(test,step,graph,i,blocked)
        if blocked:
            assert all(l['source']=='history' and l['age']>=(d+1)*.1-1.e-5 for l in test.topology['lanes'])
            if d>=15:assert not test.topology['lanes'] and not test.topology['chains']
        y=b.data.references(i)[1]
        observe('clear',arms(m),y)
        if d in TIMES:
            observe(f'{start}-{d}',arms(test),y)
            if d==9:observe('both',arms(test),y)
        base=previous[j]['now']
        check=graph_data(test.before)
        assert check['links']==base['links'] and check['lanes']==[{k:v[k] for k in ('p','id','age')} for v in base['lanes']],('V3 mismatch',c,j)
        now=extra(test.topology,y)
        records.append(dict(prev=base,now=now,ref=previous[j]['ref'],links=previous[j]['links'],blocked=blocked))
    prefix='protected' if PROTECTED else 'sensor' if AUTO else 'key'
    with gzip.open(OUT/f'{prefix}-{c:02d}.gz','wt',compresslevel=1) as f:
        json.dump(records,f,allow_nan=False,separators=(',',':'))
    return c,totals

def report(cnt):
    m=LaneGraphMetrics();m.count.update(cnt)
    r=m.report()
    tp=cnt['matched_lanes'];p=cnt['predicted_lanes'];n=cnt['target_lanes']
    r.update(tp=tp,pred=p,f1=2*tp/max(1,p+n),side_m=cnt['side_sum']/max(1,cnt['side_pts']),
             **{k:cnt[k] for k in ['fit','extended','half','chains','frames_with_chain','joints','verified','wrong','uncertain','fragments','true_edges']})
    return r

def main():
    manifest=digest(ROOT/'samples.json')
    assert manifest==read(V3/'stable.json')['manifest']==read(V3/'automatic.json')['manifest']
    times=time.monotonic();summary={}
    with mp.get_context('fork').Pool(10,initializer=init) as pool:
        for j,(clip,totals) in enumerate(pool.imap_unordered(one,range(50))):
            for (group,arm),cnt in totals.items():
                for split in ('all','first12' if clip<12 else 'other38'):
                    summary.setdefault((split,group,arm),Counter()).update(cnt)
            if j%10==9:print(j+1,round(time.monotonic()-times,1),flush=True)
    result={'manifest':manifest,'arms':NAMES}
    for (split,group,arm),cnt in summary.items():
        r=report(cnt)
        result.setdefault(split,{}).setdefault(group,{})[arm]=r
        if split=='all' and group in ('automatic','clear','both'):
            print(group,arm,*[r[k] for k in ('tp','pred','half','chains','verified','wrong','uncertain','extended')],
                  *[round(r[k],4) for k in ('lane_precision','lane_recall','f1','successor_recall')],flush=True)
    if PROTECTED:
        atomic_json(OUT/'protected.json',result)
        return
    if AUTO:
        baseline=read(V3/'automatic.json')['metrics']['v51']
        assert result['all']['automatic']['v3']['tp']==baseline['tp']
    else:
        assert result['all']['both']['v3']['tp']==253 and result['all']['clear']['v3']['tp']==30135
    atomic_json(OUT/('automatic.json' if AUTO else 'results.json'),result)
if __name__=='__main__':main()
