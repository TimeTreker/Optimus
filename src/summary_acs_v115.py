"""Read-only reporting of all four checkpoints and paired V1.15 treatments."""
from pathlib import Path
from check_acs_v115 import (decode,stats,verify,WEB,SOURCES,read,save,Counter,defaultdict,compare,csv)


def generate(row):
    root=WEB/f"g{row['group']}"
    if not (root/'verified.json').exists():
        return verify(row)
    return read(root/'index.json')


def recovery():
    """Revisit the original audit cohort at the exact frame and cell indices."""
    root=WEB/'audit'
    with (root/'frames.csv').open() as fd:
        rows=list(csv.DictReader(fd))
    per_path=defaultdict(Counter)
    records=[]
    for row in rows:
        if not int(row['valid']):continue
        d=read(WEB/'g4'/row['tag']/f"{int(row['index'])}.json")
        assert d['frame']==int(row['frame']) and d['valid']
        a,b,c=(d['scores'][k] for k in ('frozen','previous','trial'))
        assert not (a['rerun_diff'] or b['rerun_diff'])
        assert (a['hit'],b['hit'],a['fp'],b['fp'])==tuple(int(row[k]) for k in ('atp','btp','afp','bfp'))
        truth=decode(d['fixed'])
        positive=((truth&32)>0)&((truth&3)==2)
        start,before,now=((decode(d['masks'][k])&3)==2 for k in ('frozen','previous','trial'))
        lost=positive&start&~before
        assert int(lost.sum())==int(row['lost_total'])
        def difference(x,y):
            assert x['occ']==y['occ']
            return x['hit']*(y['occ']+y['fp'])-y['hit']*(x['occ']+x['fp'])
        old=int(row['down'])
        assert old==int(difference(a,b)>0)
        change=difference(c,b)
        back=difference(c,a)
        s=dict(valid=1,previous_down=old,improved=int(change>0),worse=int(change<0),
               recovered=int(old and back>=0),partial=int(old and back<0 and change>0),
               tied=int(old and change==0),further_down=int(old and change<0),
               new_drop=int(not old and back<0 and c['occ']>0),
               lost=int(lost.sum()),restored=int((lost&now).sum()),
               new_loss=int((positive&start&before&~now).sum()))
        per_path[row['path']].update(s)
        records.append(dict(tag=row['tag'],path=row['path'],frame=row['frame'],**s))
    all_paths=sum(per_path.values(),Counter())
    assert (all_paths['valid'],all_paths['previous_down'],all_paths['lost'])==(1734,497,4447)
    assert sum(all_paths[k] for k in ('recovered','partial','tied','further_down'))==497
    dest=root/'recovery.csv'
    with dest.with_suffix('.tmp').open('w') as out:
        w=csv.DictWriter(out,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    dest.with_suffix('.tmp').replace(dest)
    save(root/'recovery.json',dict(paths=per_path,totals=all_paths))
    return all_paths


def report(rows,parts):
    diagnosed=set(map(int,read(WEB/'audit/report.json')['paths']))
    paths={r['path'] for r in rows if r['split']=='new'}
    assert len(paths)==17 and len(paths-diagnosed)==13
    last=set(map(int,read(Path('/v114/web/audit/report.json'))['paths']))
    assert last.isdisjoint(diagnosed) and len(last)==10 and last<=paths
    groups={}
    pairs={}
    for k,s in [('new',paths),('down',diagnosed),('rest',paths-diagnosed),('prior',last),('other',paths-last-diagnosed)]:
        if k!='new':
            grouped=defaultdict(Counter)
            for p in s:
                for name,c in parts['path-'+str(p)].items():grouped[name].update(c)
            groups[k]=grouped
        pairs[k]={n:compare(s,parts,n) for n in SOURCES if n!='trial'}
    save(WEB/'g4/paired.json',pairs)
    out=defaultdict(Counter)
    examples=defaultdict(list)
    tags={}
    trace=defaultdict(list)
    for r in rows:
        tags.setdefault(r['tag'],{k:r[k] for k in ('tag','path','split')})
        if not r['valid']:continue
        for k,c in r['scores'].items():out[k].update(c)
        old,trial=r['scores']['previous'],r['scores']['trial']
        a,b=stats(old),stats(trial)
        # Select examples after evaluation, without changing any thresholds.
        trace[r['path']].append(dict(tag=r['tag'],frame=r['frame'],
            iou=b['occ']-a['occ'] if None not in (b['occ'],a['occ']) else None,
            gap=trial['long']-old['long'],inside=trial['in_fp']-old['in_fp']))
        def add(key,task,x,y,sign=1):
            if x is not None and y is not None:
                examples[key].append(dict(tag=r['tag'],frame=r['frame'],path=r['path'],task=task,
                                          prev=x,now=y,value=sign*(y-x)))
        if trial.get('low',0)>0:add('low','inside',old.get('low_hit',0),trial.get('low_hit',0))
        if r['path'] in diagnosed:
            add('far','occ',old['far_fp'],trial['far_fp'],-1)
        if r['split']=='new':
            add('edge','occ',old['hit'],trial['hit'])
            add('miss','boundary',a['precision'],b['precision'],-1)
        if old['occ']>10:
            add('regression','occ',a['occ'],b['occ'],-1)
        add('inside','inside',old['in_fp'],trial['in_fp'])
    groups['all']=out
    examples_by_path={}
    for path,frames in trace.items():
        def example(key,sign):
            candidates=[v for v in frames if v[key] is not None and v[key]*sign>0]
            return max(candidates,key=lambda v:v[key]*sign,default=None)
        examples_by_path[path]=dict(group=('down' if path in diagnosed else 'prior' if path in last
                                          else 'other' if path in paths else 'repeat'),
            gain=example('iou',1),loss=example('iou',-1),gap=example('gap',-1),inside=example('inside',1))
        assert len(frames)==parts['path-'+str(path)]['trial']['n']
    assert len(examples_by_path)==22
    for group in groups.values():
        for k in SOURCES:
            assert group[k]['n']==group['trial']['n']
            for name in ('road_tp','road_union','road_gt'):
                assert group[k][name]==group['trial'][name]
    case={k:max(v,key=lambda x:x['value']) for k,v in examples.items()}
    assert len(case)==6 and len(tags)==43
    p=pairs['new']['previous']
    lines=[f"相比 V1.14，17 条路径中占用 IoU 改善 {p['occ']['improved']} 条，下降 {p['occ']['worse']} 条。"]
    for name,title in [('down','逐帧诊断过的 4 条'),('rest','其他 13 条')]:
        d=pairs[name]['previous']['occ']
        lines.append(f"{title}路径，平均变化 {100*d['delta']:+.2f} 个百分点。")
    v=out['trial']
    u=out['uniform']
    lines.append(f"等权 → 分区，通行区误报 {u['focus_fp']} → {v['focus_fp']} 格，远区误报 {u['far_fp']} → {v['far_fp']} 格。")
    lines.append("均为同城开发数据。低凸起样本仅来自路径 832。")
    save(WEB/'final.json',dict(groups=groups,paired=p,clips=list(tags.values()),cases=case,by_path=examples_by_path,recovery=recovery(),
                               regions=read(WEB/'g4/verified.json')['regions'],
                               interpret=''.join(lines),changes=read(WEB/'g4/verified.json')['changes']))
    print('FINAL',case,''.join(lines),flush=True)


def main():
    results=read(WEB/'group-results.json')
    for r in results:
        rows=generate(r)
        root=WEB/f"g{r['group']}"
        target=root/'frames.csv'
        with target.with_suffix('.tmp').open('w') as fd:
            keys=['tag','path','frame','index','split','fresh']
            cols=['focus_tp','rim_tp','far_tp','focus_fp','rim_fp','far_fp','long','edge_hit','edge_pred','in_bad','in_fp','low','low_hit','bad','hit']
            def frame_stats(c):
                v=stats(c)
                v['in_bad_rate']=v.pop('bad')
                v['in_fp_per_frame']=v.pop('fp')
                return v
            fields=[*keys,'model',*frame_stats(rows[0]['scores']['trial']),*cols]
            assert len(set(fields))==len(fields)
            w=csv.DictWriter(fd,fieldnames=fields)
            w.writeheader()
            for record in rows:
                if record['valid']:
                    for name,c in record['scores'].items():
                        w.writerow(dict({k:record[k] for k in keys},model=name,**frame_stats(c),**{k:c.get(k,0) for k in cols}))
        target.with_suffix('.tmp').replace(target)
        if r['group']==4:report(rows,r['metrics'])


if __name__=='__main__':main()
