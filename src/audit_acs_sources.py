"""Reproduce the pre-training coverage audit in the ACS Docker environment. Read only."""
from pathlib import Path
from collections import Counter
import hashlib,json
import numpy as np
from metis_joint_data import RIG,CAMERAS,splits
from town15_scene_targets import outside_vehicle
from lidar_camera_alignment import project
from itertools import combinations
from bev_policy import lidar_grid
import gzip,base64
dev=splits()[1]
root=Path('/reference/viewer')
summary=json.loads((root/'paired-summary.json').read_text())
aggregate=Counter(); geometry=[];overlap=[]; geom_total=Counter()
print('rig fov',[RIG[k]['attributes']['fov'] for k in CAMERAS])
cameras=list(CAMERAS)
names=cameras+['lidar']
print('sensors',names)
print('rig',[(n,RIG[n]['attributes'],RIG[n]['mount']) for n in ['front','lidar']])
dts=[];skews=[];keys=Counter(); gaps=Counter(); n=0
sample=[]
pairs=list(combinations(range(4),2))
for e in dev:
    folder=Path(e['folder'])
    content=(folder/'samples.jsonl').read_bytes()
    assert hashlib.sha256(content).hexdigest()==e['sha']
    rows=[json.loads(line) for line in content.splitlines()]
    n+=len(rows)
    for r in rows:
        keys.update(r.keys())
        ts=[r['capture_times_s'][k] for k in names]
        skews.append(max(ts)-min(ts))
    dts.extend(np.diff([r['sim_time_s'] for r in rows]))
    gaps.update(np.diff([r['frame'] for r in rows]).tolist())
    with gzip.open(root/'guarded'/(e['tag']+'.json.gz'),'rt') as f:
        run=json.load(f)
    assert run['model']==summary['sha']['guarded'] and run['sha']==e['sha'] and len(run['rows'])==len(rows)
    for i in range(len(rows)):
        r=rows[i];pc=np.load(folder/r['files']['lidar'],allow_pickle=False)
        item=run['rows'][i]
        assert item['frame']==r['frame']
        a=np.frombuffer(base64.b64decode(item['writing']),'u1').reshape(4,32,32)
        total=a.sum(0)
        writing=total>=13
        ls=lidar_grid(pc,RIG['lidar']['mount'])
        missing=(ls[:4].sum(0)==0)
        high=(ls[1:4].sum(0)>0)
        aggregate.update(written=int(writing.sum()),noraw=int((writing&missing).sum()),written_high=int((writing&high).sum()),
                         return_notwritten=int(((~writing)&(~missing)).sum()),total_return=int((~missing).sum()),
                         sumalpha=int(total[writing].sum()),missingalpha=int(total[writing&missing].sum()))
        raw=outside_vehicle(pc)
        pts=raw[:,:3]+np.array(RIG['lidar']['mount']['xyz_m'],np.float32)
        masks=[]; patches=[];near=[]
        for c in cameras:
            cam=RIG[c]
            w,h=[int(cam['attributes'][k]) for k in ('image_size_x','image_size_y')]
            u,v,z=[a[0] for a in project(pts,cam,[cam['mount']['yaw_deg']])]
            mask=(z>.5)&(u>=-.5)&(u<w-.5)&(v>=-.5)&(v<h-.5)
            masks.append(mask)
            visible=np.zeros(len(pts),bool)
            ids=np.flatnonzero(mask)
            cell=(np.floor((v[ids]+.5)/4)*np.ceil(w/4)+np.floor((u[ids]+.5)/4)).astype(int)
            buf=np.full(int(np.ceil(w/4)*np.ceil(h/4)),np.inf)
            np.minimum.at(buf,cell,z[ids])
            visible[ids]=z[ids]<=buf[cell]+.25
            near.append(visible)
            patches.append(len(np.unique(np.floor((u[mask]+.5)*384/w/16)+24*np.floor((v[mask]+.5)*216/h/16))))
        seen=np.sum(masks,0)
        core=(pts[:,0]>=-8)&(pts[:,0]<28)&(np.abs(pts[:,1])<16)
        surfaces=np.sum(near,axis=0)
        geom_total.update(raw=len(pts),core=int(core.sum()),core1=int(((surfaces>0)&core).sum()),
                          core2=int(((surfaces>1)&core).sum()),one=int((surfaces>0).sum()),two=int((surfaces>1).sum()))
        geometry.append([int(visible.sum()) for visible in near])
        overlap.append([int((near[a]&near[b]).sum()) for a,b in pairs])
        ang=np.degrees(np.arctan2(raw[:,1],raw[:,0]))
        sample.append([len(pc),len(raw),len(np.unique(np.floor((ang+180)/5)%72)),(seen>0).sum(),(seen>1).sum(),core.sum(),((seen>0)&core).sum(),((seen>1)&core).sum(),*[m.sum() for m in masks],*patches,*[(masks[a]&masks[b]).sum() for a,b in pairs]])
s=np.asarray(sample)
print('frames,recordings,keys',n,len(dev),keys)
print('sim dt ms min median max',np.round(np.quantile(dts,[0,.5,1])*1000,4).tolist(),'frame delta',gaps,'max capture spread ms',1000*max(skews))
print('sample count',len(s),'totals',s.sum(0).tolist(),'median',np.median(s,axis=0).tolist())
print('examined pairs',[(cameras[a],cameras[b]) for a,b in pairs],'pair zero frames',(s[:,16:]==0).sum(0).tolist())
print('multi / at least one',s[:,4].sum()/s[:,3].sum(),'core',s[:,7].sum()/s[:,6].sum(),'zero union',int((s[:,3]==0).sum()))
print('aggregate',dict(aggregate))
print('no_return_rate',aggregate['noraw']/aggregate['written'],'no_return_mass',aggregate['missingalpha']/aggregate['sumalpha'])
print('surface',dict(geom_total),'multi',geom_total['two']/geom_total['one'],'in core',geom_total['core2']/geom_total['core1'])
print('median surface',np.median(geometry,axis=0).tolist(),np.median(overlap,axis=0).tolist(),'empty',(np.array(overlap)==0).sum(0).tolist())
