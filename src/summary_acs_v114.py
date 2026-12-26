"""Read-only reporting of all four checkpoints and paired V1.14 treatments."""
from check_acs_v114 import (stats,verify,WEB,SOURCES,read,save,Counter,defaultdict,compare,csv)


def generate(row):
    root=WEB/f"g{row['group']}"
    if not (root/'verified.json').exists():
        return verify(row)
    return read(root/'index.json')


def report(rows,parts):
    diagnosed=set(map(int,read(WEB/'audit/report.json')['paths']))
    paths={r['path'] for r in rows if r['split']=='new'}
    assert len(paths)==17 and len(paths-diagnosed)==7
    groups={}
    pairs={}
    for k,s in [('new',paths),('down',diagnosed),('rest',paths-diagnosed)]:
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
    for r in rows:
        tags.setdefault(r['tag'],{k:r[k] for k in ('tag','path','split')})
        if not r['valid']:continue
        for k,c in r['scores'].items():out[k].update(c)
        old,trial=r['scores']['frozen'],r['scores']['trial']
        a,b=stats(old),stats(trial)
        def add(key,task,x,y,sign=1):
            if x is not None and y is not None:
                examples[key].append(dict(tag=r['tag'],frame=r['frame'],path=r['path'],task=task,
                                          prev=x,now=y,value=sign*(y-x)))
        if trial.get('low',0)>0:add('low','inside',old.get('low_hit',0),trial.get('low_hit',0))
        if r['path'] in diagnosed:
            add('far','occ',old['far_fp'],trial['far_fp'],-1)
        if r['split']=='new':
            add('edge','boundary',a['precision'],b['precision'])
            add('miss','boundary',a['edge'],b['edge'],-1)
        if old['occ']>10:
            add('regression','occ',a['occ'],b['occ'],-1)
        add('inside','inside',old['in_fp'],trial['in_fp'])
    groups['all']=out
    for group in groups.values():
        for k in SOURCES:
            assert group[k]['n']==group['trial']['n']
            for name in ('road_tp','road_union','road_gt'):
                if k!='moving':assert group[k][name]==group['trial'][name]
    case={k:max(v,key=lambda x:x['value']) for k,v in examples.items()}
    assert len(case)==6 and len(tags)==43
    p=pairs['new']['frozen']
    lines=[f"相比 V1.13，17 条路径中占用 IoU 改善 {p['occ']['improved']} 条，下降 {p['occ']['worse']} 条。"]
    for name,title in [('down','逐帧诊断过的 10 条'),('rest','其他 7 条')]:
        d=pairs[name]['frozen']['occ']
        lines.append(f"{title}路径，平均变化 {100*d['delta']:+.2f} 个百分点。")
    v=out['trial']
    u=out['uniform']
    lines.append(f"等权 → 分区，通行区误报 {u['focus_fp']} → {v['focus_fp']} 格，远区误报 {u['far_fp']} → {v['far_fp']} 格。")
    lines.append("均为同城开发数据。低凸起样本仅来自路径 832。")
    save(WEB/'final.json',dict(groups=groups,paired=p,clips=list(tags.values()),cases=case,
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
            cols=['focus_fp','rim_fp','far_fp','in_bad','in_fp','low','low_hit','bad','hit']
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
