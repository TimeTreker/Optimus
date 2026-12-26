"""Paired sensor sensitivity control. Never used for training or checkpoint selection.
One delivered scan per 10-frame window, temporary height perturbations of a
1.2 x 1.2 m square. Keep images fixed. Rebuild all LiDAR-derived depth grids.
"""
from pathlib import Path
from collections import Counter
import sys
import torch
import numpy as np
from acs_v111 import load_model
from acs_v110_evidence import current_scan,aligned
from acs_v111_review import read,save,ROOT,WEB,amp,attach,Stream,BASE,decode
from acs_native_stream import VIEWS,project,native,RIG,outside_vehicle
from train_acs_v111 import EXIT
from calibrate_acs_v111 import calibrate,adjusted
from acs_v110_review import Review,summarize
from acs_v111_review import augment
from acs_v12_labels import CELLS


def zbuffer(points):
    images=[]
    for name in VIEWS:
        camera=RIG[name]
        u,v,z=(a[0] for a in project(points[:,:3],camera,[camera['mount']['yaw_deg']]))
        gx,gy=2*(u+.5)/480-1,2*((v+.5)*504/270+4)/512-1
        ok=(z>.5)&(abs(gx)<=1-1/56)&(abs(gy)<=1-1/32)
        idx=(v//4).astype(int)*120+(u//4).astype(int)
        depth=np.full(68*120,256.,'f4')
        np.minimum.at(depth,idx[ok],z[ok])
        images.append(depth.reshape(68,120))
    return torch.from_numpy(np.stack(images))


def propose(clip,raw):
    # No label, road map or model output is used to select the cells.
    for j,f in enumerate(raw[0]):
        event=current_scan(f)
        if event is None:continue
        i=f.index
        scan=outside_vehicle(np.load(clip.supervision.files[i],allow_pickle=False)).copy()
        scan[:,:3]+=np.asarray(RIG['lidar']['mount']['xyz_m'],'f4')
        keep,x,cell=native(scan)
        assert torch.equal(x,raw[2][i][0]) and torch.equal(cell,raw[2][i][1])
        if i in raw[3]:assert torch.equal(zbuffer(scan),raw[3][i])
        _,idx,ok=aligned(x,f,event)
        ids=idx[ok].numpy()
        sel=keep[ok.numpy()]
        z=scan[sel,2]
        area=(abs(CELLS[ids,0]-8.)<=3.)&(abs(CELLS[ids,1])<2.5)
        targets=np.unique(ids[area])
        for k in targets[np.argsort(np.linalg.norm(CELLS[targets]-[8.,0.],axis=1),kind='stable')]:
            patch=(abs(ids//100-k//100)<=1)&(abs(ids%100-k%100)<=1)
            if patch.sum()<3 or len(np.unique(ids[patch]))<2:continue
            if np.ptp(z[patch])>.14 or abs(np.median(z[patch]))>.45:continue
            return j,f,scan,sel[patch],np.unique(ids[patch])
    return None


def perturb(raw,item,dz):
    j,f,scan,index,keys=item
    changed=scan.copy()
    changed[index,2]+=dz
    _,x,cell=native(changed)
    scans=dict(raw[2])
    depth=dict(raw[3])
    assert torch.equal(cell,scans[f.index][1])
    scans[f.index]=(x,cell)
    if f.index in depth:depth[f.index]=zbuffer(changed)
    return raw[0],raw[1],scans,depth


@torch.no_grad()
def main(quick):
    torch.set_num_threads(4)
    ix=read(WEB/'groups-10k.json')
    entries={e['tag']:e for e in read(ROOT/'manifest.json')['dev']}
    if not quick:
        assert read(WEB/'live.json')['phase']=='done'
        net,head,meta=load_model(ROOT/'groups/group-004.pt','cuda')
        assert meta['trained']==40000
        scale=calibrate(net,head,ix)
        review=Review('scaled4',4)
    rows=[]
    counts=Counter()
    for tag in ix['quick']:
        state=None
        clip=Stream(entries[tag],0)
        for a,b,(raw,_,_,_,labels) in clip.batches(n=10,learn=False):
            if EXIT.exists() and not quick:raise SystemExit(75)
            attach(entries[tag],raw)
            item=propose(clip,raw)
            if item is not None:
                j,f,scan,index,keys=item
                origin=perturb(raw,item,0.)
                assert torch.equal(raw[2][f.index][0],origin[2][f.index][0])
                y=labels['state'][j,0].numpy()
                maps=labels['maps'][j].numpy()
                valid=bool(labels['valid'][j,0])
                # Eligibility for reporting only. This never enters the model.
                use=keys[(y[keys]==1)&(maps[keys,0]>0)&(maps[keys,1]>0)&valid]
                if len(use):
                    if quick:
                        changed=perturb(raw,item,.6)
                        delta=changed[2][f.index][0]-raw[2][f.index][0]
                        assert int((delta[:,2]>.19).sum())==len(index) and torch.all(delta[:,[0,1,3,4,5,6]]==0)
                        print('PASS point-only perturbation, unchanged XY and original depth match',tag,f.frame,len(use))
                        return
                    row=dict(tag=tag,frame=f.frame,n=len(use),cells=use.tolist())
                    counts.update(n=len(use),windows=1)
                    for cm in (10,35,60):
                        if EXIT.exists():raise SystemExit(75)
                        variant=perturb(raw,item,cm*.01)
                        with amp('cuda'):
                            out=net(variant,state)
                            pred=head(out)
                        for key,v in [('base',out),('trial',pred)]:
                            z=v['surface'][j].argmax(-1).cpu().numpy()[use]
                            row[key+str(cm)]=int((z==2).sum())
                            counts.update({key+str(cm):row[key+str(cm)],key+'free'+str(cm):int((z==1).sum())})
                        del pred,out
                    for key,path in [('base',BASE),('trial',WEB/'trial4')]:
                        d=read(path/tag/f'{f.index}.json')
                        assert d['frame']==f.frame
                        z=decode(d['pred'])[use]&3
                        row[key+'0']=int((z==2).sum())
                        counts.update({key+'0':row[key+'0']})
                    rows.append(row)
            if not quick:
                # Only unmodified sensor packets persist to the next window.
                with amp('cuda'):
                    unmodified=net(raw,state)
                    proposal=head(unmodified)
                state=unmodified['state']
                area=proposal['chart'].clone()
                area[...,1]=adjusted(unmodified['chart'][...,1],area[...,1],scale)
                review.add(dict(chart=area,surface=proposal['surface'],observed=unmodified['observed']),raw,labels,tag)
                del area,proposal
                if item is not None and len(use):
                    z=unmodified['surface'][j].argmax(-1).cpu().numpy()[use]
                    assert int((z==2).sum())==row['base0']
                del unmodified
                save(WEB/'stress-progress.json',dict(tag=tag,index=b,n=len(rows)))
    assert not quick and counts['windows']>0
    folder=review.folder
    save(folder/'frames.json',review.rows)
    measures=augment(folder)
    values={key:summarize(c) for key,c in review.counts.items()}
    assert len(review.rows)==904 and values['overall']['n']==900
    assert values['overall']['all']==read(WEB/'trial4/complete.json')['results']['overall']['all']
    save(folder/'complete.json',dict(group=4,name='scaled4',results=values,extra=measures,scale=scale))
    note='合成点云高度扰动，仅测灵敏度。共 %d 个窗口、%d 个原始路内空闲格。'%(counts['windows'],counts['n'])
    note+='　'.join('%d cm 报占用 %d → %d'%(c,counts[f'base{c}'],counts[f'trial{c}']) for c in (0,10,35,60))
    save(WEB/'stress.json',dict(rows=rows,counts=counts,note=note))
    print(note,counts,flush=True)
    from replay_acs_v111_cases import measure
    measure(net,head,scale)


if __name__=='__main__':main('--quick' in sys.argv)
