"""CPU-only audit of label coverage, ordered geometry and clip endings."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

root=Path('/job')
out=Path('/audit')
ix=json.loads((root/'web/groups-10k.json').read_bytes())
manifest=json.loads((root/'manifest.json').read_bytes())
data={e['tag']:e for e in manifest['train']+manifest['dev']}
tables={}
for split,folder in [('expert','/expert-labels'),('scale','/out/extra')]:
    tables[split]={key:np.load(Path(folder)/(key+'.npy'),mmap_mode='r') for key in
                   ['frame','lane_count','lane_geometry','lane_links']}


def clip(tag):
    e=data[tag]
    t=tables['expert' if e['name']=='expert' else 'scale']
    start,end=e['begin'],e['end']
    with np.load(root/'ego'/(e['sha']+'.npz')) as z:
        assert np.array_equal(z['frame'],t['frame'][start:end])
        tr=z['transform'][:,0]
        v=z['car']
        valid=np.r_[np.diff(z['times'])<=150000,False]
    assert np.isfinite(tr).all() and np.isfinite(v).all()
    assert np.allclose(np.linalg.det(tr[:,:2]),-1.,atol=1e-5)
    count=t['lane_count'][start:end]
    known,edge=t['lane_links'][start:end].transpose(1,0,2,3)
    active=np.arange(known.shape[-1])[None,:]<count[:,None]
    assert not (edge & ~known).any() and not np.diagonal(edge,axis1=1,axis2=2).any()
    assert not (known&~(active[:,:,None]&active[:,None,:])).any()
    graph=t['lane_geometry'][start:end]
    i,u,w=np.where(edge&valid[:,None,None])
    gap=np.linalg.norm(graph[i,u,0,-1].astype('f4')-graph[i,w,0,0].astype('f4'),axis=1)
    f,r=np.where(active&valid[:,None])
    lane=graph[f,r].astype('f4')
    xy=lane[:,0]@tr[f,:2]+tr[f,2:3]
    assert np.isfinite(xy).all()
    dx=np.diff(xy,axis=1)
    length=np.linalg.norm(dx,axis=2).sum(axis=1)
    mid=(xy[:,5]+xy[:,6])*.5
    delta=xy[:,7]-xy[:,4]
    yaw=np.arctan2(delta[:,1],delta[:,0])
    bearing=np.rint(yaw*4/np.pi).astype(int)%8
    chord=np.linalg.norm(xy[:,-1]-xy[:,0],axis=-1)
    bins=np.bincount(bearing,minlength=8)
    # Left/right are in the original right-positive frame.
    t0=lane[:,0,7]-lane[:,0,4]
    span=lane[:,2,5]-lane[:,1,5]
    dot=t0[:,0]*span[:,1]-t0[:,1]*span[:,0]
    seed=(int(e['sha'][:8],16)+10007)&0xffffffff
    ans=dict(frames=len(v),valid=valid.sum(),lanes=len(xy),edges=len(gap),known=known[valid].sum(),
        far=(gap>4).sum(),empty=(count[valid]==0).sum(),many=(count[valid]>=8).sum(),
        junction=(edge[valid].any((1,2))).sum(),signed_turn=v[:,1].sum(),turn=np.abs(v[:,1]).sum(),
        speed=v[:,0].sum(),stopped=(v[:,0]<.5).sum(),length=length.sum(),short=(length<10).sum(),
        long=(length>=30).sum(),bent=((length-chord)>.1).sum(),straight=(bearing%4==0).sum(),
        neg=(dot<-.001).sum(),ambiguous=(np.abs(dot)<=.001).sum(),forward=bins[0],back=bins[4],
        positive_lateral=(mid[:,1]>0).sum(),high_turn=(np.abs(v[:,1])>.12).sum(),
        expert=len(v) if e['name']=='expert' else 0,
        hold=len(v) if e['name']!='dev' and seed%3==0 else 0,
        near_zero=(length<.1).sum(),joint_turn=(yaw.sum()))
    # Last 200 capture positions before the unscored final frame.
    tail=f>=max(0,len(v)-201)
    ids=tail&(length>27)&(bearing%4==0)
    axis=2*np.pi*bearing[ids]/8
    chord_xy=xy[ids,-1]-xy[ids,0]
    a=np.arctan2(chord_xy[:,1],chord_xy[:,0])-axis
    angle=np.rad2deg(np.arctan2(np.sin(a),np.cos(a)))
    ans.update(tail_lanes=tail.sum(),tail_long=ids.sum(),tail_degrees=angle.sum(),
               hold_camera=seed%4 if e['name']!='dev' and seed%3==0 else -1)
    if e['name']=='dev':
        # Bounds without guessing which reference was paired by the scorer.
        nl=np.bincount(f[length>=30],minlength=len(v))
        rows=[r for r in scores if r['tag']==tag]
        assert [r['frame'] for r in rows]==t['frame'][start:end].tolist()
        h=np.array([r['stats'].get('half',0) for r in rows])
        assert np.array_equal(np.array([r['stats'].get('lanes',0) for r in rows]),count*valid)
        ans.update(hits=h.sum(),lower=np.maximum(0,h-count+nl).sum(),upper=np.minimum(h,nl).sum())
    return {k:float(v) if isinstance(v,(float,np.floating)) else int(v) for k,v in ans.items()}


def combine(tags):
    c=Counter()
    for tag in tags:
        c.update({k:v for k,v in details[tag].items() if k!="hold_camera"})
    result=dict(c)
    for k,den in [('edges','valid'),('lanes','valid'),('long','lanes'),('short','lanes'),('bent','lanes'),
            ('length','lanes'),('straight','lanes'),('turn','frames'),('signed_turn','frames'),('speed','frames'),
            ('stopped','frames'),('junction','valid'),('hold','frames'),('positive_lateral','lanes'),('far','edges')]:
        result[k+'_rate']=round(c[k]/max(c[den],1),5)
    result["tail_angle"]=c["tail_degrees"]/max(1,c["tail_long"])
    return result


scores=json.loads((root/'web/group-003-frames.json').read_bytes())
details={}
summary={}
for g in ix['groups'][:6]+[dict(id='dev',tags=ix['quick'])]:
    tags=g['tags']
    for tag in tags:
        details[tag]=clip(tag)
    s={k:combine(sub) for k,sub in [('all',tags),('last3',tags[-3:]),('last',tags[-1:])]}
    summary[g['id']]=s
    for k in s:
        print(g['id'],k,tags[-1],*[s[k][f] for f in ['frames','lanes','edges','known','far','neg','near_zero','lanes_rate','length_rate','short_rate','long_rate','straight_rate','bent_rate','junction_rate','turn_rate','speed_rate','stopped_rate','hold_rate']],flush=True)
(out/'distribution-detail.json').write_text(json.dumps(dict(clips=details,groups=summary),allow_nan=False))

