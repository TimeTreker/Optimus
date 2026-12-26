"""Post-training control: identical checkpoint, stricter definition of duplicates."""
from collections import Counter,defaultdict
import numpy as np
import torch
from acs_staged import ROOT,WEB,amp,read,save
from acs_v18 import CUT,load_model
from acs_v18_review import score, heading, subsets, display, context, Stream, attach, metrics


def narrow(xy,confidence):
    x=xy.detach().float().cpu().numpy()
    centers=x[:,5:7].mean(1)
    u=x[:,-1]-x[:,0]
    u=u/np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1.e-5)
    kept=defaultdict(list)
    removed=[]
    for i in np.argsort(-confidence.detach().float().cpu().numpy(),kind='stable'):
        a,b=np.floor(centers[i]/.8).astype(int)
        ids=[k for r in (a-1,a,a+1) for c in (b-1,b,b+1) for k in kept.get((r,c),())]
        if ids:
            ix=np.asarray(ids)
            d=np.linalg.norm(x[ix]-x[i],axis=-1)
            if ((u[ix]@u[i]>.965)&(d.mean(1)<.5)&(d.max(1)<.8)).any():
                removed.append(int(i))
                continue
        kept[a,b].append(int(i))
    return removed


def conservative(net,out,protect=False,*,floor_only=False):
    head=net.lanes
    tile=out['tile']
    raw=head.publish(tile)
    scored,_=head.proposals(tile,raw)
    if protect or floor_only:
        # Protect short fragments from a second negative adjustment. Additional
        # logit credit uses the raw geometric quality, not the reference length.
        from acs_v18 import pad,FLOOR
        ids,valid=pad(raw.sigmoid()>=FLOOR)
        _,r=head.refine(tile,ids)
        length=r['xy'].diff(dim=2).norm(dim=-1).sum(-1)
        gate=((10.-length)/2.).clamp(0.,1.)
        fit=tile[...,-8:].flatten(1).gather(1,ids).sigmoid()
        credit=0. if floor_only else (3.*(fit-.5)).clamp(0.,1.)
        base=raw.gather(1,ids)
        cur=scored.gather(1,ids)
        adjust=((torch.maximum(base,cur)+credit).minimum(base+1.4)-cur)*gate
        scored.scatter_add_(1,ids,adjust*valid)
    for j in range(len(scored)):
        ids=torch.where(scored[j].sigmoid()>=CUT)[0]
        if len(ids)>1:
            xy=head.geometry(tile[j:j+1],ids[None])['xy'][0]
            drop=narrow(xy,scored[j,ids])
            if drop:
                scored[j,ids[drop]]=-30.
    return dict(out,score=scored)


def capture(net,out,raw,labels,clip,group,arm):
    folder=WEB/arm/str(group)/clip.e['tag']
    folder.mkdir(exist_ok=True,parents=True)
    for j,(f,r) in enumerate(zip(raw[0],display(net,out,labels,raw,clip))):
        r.update(speed=f.ego[0]*12,truth=labels['centers'][j,labels['mask'][j]].numpy().round(3).tolist(),
                 prior=context(f))
        save(folder/f'{f.index}.json',r)


@torch.inference_mode()
def run(floor_only=False):
    torch.set_num_threads(4)
    manifest=read(ROOT/'manifest.json')
    tags=read(WEB/'groups-10k.json')['quick']
    entries={e['tag']:e for e in manifest['dev']}
    previous=read(WEB/'group-results.json')
    assert len(previous)==4
    assert read(WEB/'live.json')['phase']=='done'
    strategies=('floor',) if floor_only else ('nms','protect')
    dest=WEB/('floor-results.json' if floor_only else 'nms-results.json')
    result=read(dest) if dest.exists() else []
    for group in range(len(result)+1,5):
        net,_,trained=load_model(ROOT/f'groups/group-{group:03d}.pt',True,'cuda')
        assert trained==group*10000
        # Original evaluation resumed before the first training step.
        # Reproduce the default writer and also report the fused-kernel replay.
        archived=previous[group-1]
        if 'writer_fast' in archived:
            net.writer.fast=archived['writer_fast']
        else:
            marker=f"START {trained} {archived['steps']} {group-1}"
            net.writer.fast=marker not in (ROOT/'cuda.log').read_text().splitlines()
        resumed=not net.writer.fast and not floor_only
        fused_count=Counter()
        fused_rows=[]
        counters=[Counter() for _ in strategies]
        base=Counter()
        allrows=[[] for _ in strategies]
        path=WEB/f'group-{group:03d}-frames.json'
        official=read(path)
        for tag in tags:
            e=entries[tag]
            clip=Stream(e,0)
            state=None
            fused_state=None
            for a,b,(raw,_,_,_,labels) in clip.batches(n=10,learn=False):
                if (ROOT/'yield-request').exists():
                    raise SystemExit(75)
                attach(e,raw)
                with amp('cuda'):
                    out=net(raw,state,auxiliary=True)
                state=out['state']
                if resumed:
                    net.writer.fast=True
                    with amp('cuda'):
                        fast=net(raw,fused_state,auxiliary=True)
                    fused_state=fast['state']
                    fused_rows.extend(score(net,fast,labels,raw,tag,fused_count))
                    del fast
                    net.writer.fast=False
                held=score(net,out,labels,raw,tag,base)
                for k,arm in enumerate(strategies):
                    rows=allrows[k]
                    adjusted=conservative(net,out,arm=='protect',floor_only=arm=='floor')
                    new=score(net,adjusted,labels,raw,tag,counters[k])
                    for old,r in zip(held,new):
                        ref=official[len(rows)]
                        assert all(ref[z]==r[z]==old[z] for z in ('frame','index','tag'))
                        assert all(ref['stats'].get(z,0)==old['stats'].get(z,0)
                                   for z in ('half','matches','proposals','correct','mislinks')),(group,tag,r['frame'],ref['stats'],old['stats'])
                        rows.append(r)
                    if (tag=='dev-212' and a<150) or (tag=='dev-691' and a<20):
                        capture(net,adjusted,raw,labels,clip,group,arm)
                    del adjusted
                del out
            print('SCORED',group,tag,len(rows),flush=True)
        if resumed:
            assert len(fused_rows)==904
            fast_result=metrics(fused_count)
            fast_result.update(direction=heading(fused_count),matches=fused_count['matches'],proposals=fused_count['proposals'])
            save(WEB/f'group-{group:03d}-fused.json',dict(metrics=fast_result,rows=fused_rows))
        arms={}
        for k,arm in enumerate(strategies):
            cnt,rows=counters[k],allrows[k]
            assert len(rows)==904 and cnt['lanes']==4712
            r=metrics(cnt)
            r.pop('chart_iou')
            r.update(group=group,proposals=cnt['proposals'],matches=cnt['matches'],direction=heading(cnt),sets=subsets(cnt))
            assert base['matches']==previous[group-1]['metrics']['matches']
            save(WEB/f'{arm}-{group}.json',rows)
            arms[arm]=r
            print(arm,group,r['lane_f1'],r['half'],r['sets'],flush=True)
        result.append(arms)
        save(dest,result)
        del net
    print('PASS 4 x 904',flush=True)


if __name__=='__main__':
    import sys
    run('--floor-only' in sys.argv)
