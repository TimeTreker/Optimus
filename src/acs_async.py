"""ACS-BEV E7. A single recurrent state, independently dated sources, atomic reads."""
import torch
from torch import nn
from torch.nn import functional as F

from acs_bev import ACS, SourceMap, C, V, masked_weights, age_and_warp
from learned_camera_lift import IMAGE_TOKENS
from acs_clock import DEADLINE


def elapse(state,us,ttl):
    if not us:
        return state
    assert us>=0
    f,s,age=state.split((C,1,1),2)
    age=age+us
    s=s*(.94**(us/100000))
    live=(s>.02)&(age<=ttl)
    return torch.cat((f*live,s*live,age*live),2)


def delayed_views(enc,x):
    # Same single-view path as LearnedCameraLift, with no other camera keys.
    camera=x['late_cameras']
    imgs=x['late_images'].float()/255
    m=enc.camera_lift
    tokens=m.image_grid(imgs,enc.encode_camera_images(imgs)).flatten(2).transpose(1,2)
    tokens=tokens+m.image_position+m.camera_id[camera]
    q=m.view_norm(tokens)
    summary=F.avg_pool2d(q.transpose(1,2).unflatten(2,IMAGE_TOKENS),2).flatten(2).transpose(1,2)
    delta,_=m.view_attention(q,summary,summary,need_weights=False)
    return m.token_norm(tokens+delta)


def camera_in_current_axes(rig,motion):
    x,y,angle=motion.unbind(-1)
    c,s=angle.cos(),angle.sin()
    out=rig.clone()
    dx,dy=rig[:,0]-x,rig[:,1]-y
    out[:,0]=dx*c+dy*s
    out[:,1]=dy*c-dx*s
    out[:,3]=rig[:,3]-angle
    return out


def ground_pairs(enc,scan,step):
    # Ground returns on both sides, similar reflectance and no elevated returns
    # in a 3x3 neighbourhood. This is a conservative static proxy, not truth.
    ground=(scan[:,:1]>0)&(F.max_pool2d(scan[:,1:4].sum(1,True),3,1,1)==0)
    prev=enc.warp_old(torch.cat((ground.float(),scan[:,4:5]),1)[:-1],step[1:])
    return ground[1:]&(prev[:,:1]>.95)&((prev[:,1:]-scan[1:,4:5]).abs()<.12)


class AsyncMap(SourceMap):
    def __init__(self):
        super().__init__()
        self.delay=nn.Linear(1,C)
        self.decoder=nn.Sequential(nn.Linear(C,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,384))
        nn.init.zeros_(self.delay.bias)

    def late_bank(self,enc,rig,x,batches):
        by_index={k:(j,source) for j,(_,_,groups) in enumerate(batches)
                  for _,_,items in groups for source,_,k in items if k>=0}
        if not by_index:
            return {}
        result={}
        cams=[i for i in range(len(by_index)) if by_index[i][1]<4]
        if cams:
            xy=camera_in_current_axes(torch.stack([rig[by_index[k]] for k in cams]),x['late_motion'])
            # No synchronous laser depth may be borrowed from the future.
            grid,visible=self.anchors(xy[:,None],xy.new_zeros(len(cams),5,32,32))
            view=self.project(delayed_views(enc,x)).transpose(1,2).unflatten(-1,IMAGE_TOKENS)
            value=F.grid_sample(view,grid[:,0,0],align_corners=False)
            for p,k in enumerate(cams):
                result[k]=(F.pad(value[p,:,None],(0,0,0,0,0,3)),visible[p,0])
        if 'late_points' in x:
            _,cloud,seen=self.points(x['late_points'],x['late_cell'],len(by_index))
            value=self.pillar(cloud)
            for k,(_,m) in by_index.items():
                if m==4:
                    result[k]=(F.pad(value[k,:,None],(0,0,0,0,0,3)),F.pad(seen[k],(0,0,0,0,0,3)))
        return result

    def write(self,state,ids,kv,mask,delay):
        # Parallel queries all read the same published predecessor. If two
        # captures from one sensor coalesce, normalize their evidence per cell.
        f,s,age=state.split((C,1,1),2)
        past=(f*s).sum(1)/s.sum(1).clamp_min(1)
        q=self.q(torch.cat((past,self.position,s.squeeze(2),(age/self.ttl).squeeze(2)),1))
        z=delay/1.e6
        q=q+self.id[0,ids]+self.delay(z[:,0,0])[:,:,None,None]
        k,v=kv.split(C,1)
        score=(k*q[:,:,None]).sum(1)/C**.5
        att=masked_weights(score,mask,1)
        obs=(v*att[:,None]).sum(2)
        agree=(score*att).sum(1,keepdim=True)
        history,support,prior_age=f[0,ids],s[0,ids],age[0,ids]
        valid=mask.any(1,keepdim=True)&((support==0)|(delay<prior_age))&(delay<=self.ttl[0,ids])
        a=prior_age/self.ttl[0,ids]
        gate,rank=self.reliability(torch.cat((history,obs,support,a,agree),1)).split(1,1)
        strength=torch.where(support>0,gate.sigmoid(),1.)*valid
        value=history+strength*(obs-history)
        weight=support+strength*(1-support)
        # One recurrent chain, never a refresh by another sensor.
        prev=state[0]
        updated=[]; fresh=[]; written=[]
        for m in range(V):
            which=[i for i,j in enumerate(ids) if j==m]
            if not which:
                updated.append(prev[m])
                fresh.append(torch.zeros_like(prev[m,:C]))
                written.append(torch.zeros_like(prev[m,:1],dtype=torch.bool))
                continue
            if len(which)==1:
                i=which[0]
                ok=valid[i]
                new=torch.cat((value[i],weight[i],delay[i].expand_as(weight[i])),0)
                item=obs[i]
            else:
                ok=valid[which].any(0)
                w=masked_weights(rank[which]-z[which],valid[which],0)
                stamp=delay[which].masked_fill(~valid[which],float('inf')).amin(0)
                new=torch.cat(((w*value[which]).sum(0),(w*weight[which]).sum(0),stamp),0)
                item=(w*obs[which]).sum(0)
            updated.append(torch.where(ok,new,prev[m]))
            fresh.append(item*ok)
            written.append(ok)
        return torch.stack(updated)[None],torch.stack(fresh),torch.stack(written)

    def run(self,enc,x,old,main,ground,laser,late,hold=-1):
        state=main[0].new_zeros(1,V,C+2,32,32) if old is None else old.unflatten(1,(V,C+2))
        outputs=[]; observed=[]
        for i,(prev,d,groups) in enumerate(x['plan']):
            # Commit events in a gap on the previous pose before warping.
            step=x['step'][i:i+1]
            moved=False
            fresh=state.new_zeros(V,C,32,32)
            seen=torch.zeros_like(fresh[:,:1],dtype=torch.bool)
            has_laser=False
            for u,pub,items in groups:
                assert prev<=u<=pub<=d
                state=elapse(state,u-prev,self.ttl)
                prev=u
                if not moved and u>=d-DEADLINE:
                    state=torch.cat(age_and_warp(enc,state,step,step.new_zeros(()),self.ttl),2)
                    moved=True
                    fresh=torch.zeros_like(fresh)
                    seen=torch.zeros_like(seen)
                events=[(m,t,k) for m,t,k in items if m!=hold]
                if not events:
                    continue
                has_laser=has_laser or any(m==4 and k<0 for m,t,k in events)
                choices=[]
                for m,t,k in events:
                    if k>=0:
                        choices.append(late[k])
                    elif m==4:
                        choices.append((laser[0][i],laser[1][i]))
                    else:
                        # Earlier camera writes cannot use later laser heights.
                        image,valid=main if has_laser else ground
                        choices.append((image[i,m],valid[i,m]))
                kv,valid=map(torch.stack,zip(*choices))
                ids=[m for m,_,_ in events]
                delay=state.new_tensor([t for _,t,_ in events]).reshape(-1,1,1,1)
                state,obs,written=self.write(state,ids,kv,valid,delay)
                fresh=torch.where(written,obs,fresh)
                seen=seen|written
            if not moved:
                state=torch.cat(age_and_warp(enc,state,step,step.new_zeros(()),self.ttl),2)
                fresh=torch.zeros_like(fresh)
                seen=torch.zeros_like(seen)
            state=elapse(state,d-prev,self.ttl)
            value,weight,age=state[0].split((C,1,1),1)
            _,rank=self.reliability(torch.cat((value,fresh,weight,age/self.ttl[0],seen.float()),1)).split(1,1)
            mix=masked_weights(rank+weight.clamp_min(.001).log()-age/1.e6,weight>0,0)
            feature=torch.cat(((mix*fresh).sum(0),(mix*value).sum(0),
                               weight[:,0],age[:,0]/1.e6),0)
            outputs.append(feature)
            observed.append(seen[:,0])
        return state.flatten(1,2),torch.stack(outputs),torch.stack(observed)

    def forward(self,enc,tokens,rig,x,old):
        with torch.autocast(device_type=tokens.device.type,enabled=False):
            n=len(tokens)
            scan=x['lidar'][x['back'][:,1]].float()
            points,cloud,seen=self.points(x['points'],x['cell'],n)
            grid,valid=self.anchors(rig.float(),scan)
            planes=self.project(tokens.float()).flatten(0,1).transpose(1,2).unflatten(-1,IMAGE_TOKENS)
            image=F.grid_sample(planes,grid.reshape(n*4,4*32,32,2),align_corners=False)
            image=image.reshape(n,4,2*C,4,32,32)
            _,surface=self.anchors(rig.float(),torch.zeros_like(scan))
            laser=(F.pad(self.pillar(cloud)[:,:,None],(0,0,0,0,0,3)),F.pad(seen,(0,0,0,0,0,3)))
            late=self.late_bank(enc,rig.float(),x,x['plan'])
            args=((image,valid),(image,surface),laser,late)
            memory,field,observed=self.run(enc,x,old,*args)
            known=field[:,2*C:2*C+V].sum(1,keepdim=True)>0
            out=dict(memory=memory,delta=.12*self.emit(field).tanh()*known,
                     observed=observed,points=points,field=field[:,C:2*C])
            if self.training and 'held' in x:
                # Clean start and no access to RGB after cross-view mixing, spatial
                # caches, traffic heads, original stream memory, SD or teacher.
                _,masked,seen=self.run(enc,x,None,*args,hold=x['held'])
                out.update(masked=masked[:,C:2*C],visible=seen)
            return out


class AsyncACS(ACS):
    source_type=AsyncMap
    arm='e7-full'

    def __init__(self):
        super().__init__(ssl=True)
        self.coefficients={'mv':.04,'mask':.03,'temp':.02}
        self.diagnostics={}

    def losses(self,out,x,y):
        terms=super().losses(out,x,y)
        if not self.training:
            return terms
        src=out['sources']
        enc=self.scene.encoder
        projection=self.source_map.decoder
        field=src['field']
        flat=src['masked'].permute(0,2,3,1).reshape(-1,C)
        counts=dict(cl=len(y['teacher']['index']))
        for kind in ('mv','mask'):
            match=y[kind]
            cells=match['index']
            observed=src['visible']
            # Target points need a second actual observation at the same cell.
            support=observed[:,:4].any(1) if kind=='mv' else observed[:,4]
            use=support.flatten()[cells]
            selected=cells[use]
            counts[kind]=len(selected)
            if counts[kind] and self.coefficients[kind]:
                prediction=projection(flat[selected]).float()
                target=match['value'][use].detach().float()
                loss=(1-F.cosine_similarity(prediction,target) if kind=='mv' else
                      (F.normalize(prediction,dim=-1)-target).abs().mean(1))
                w=match['weight'][use]
                terms[kind]=self.coefficients[kind]*(w*loss).sum()/w.sum().clamp_min(1.e-6)
        counts['temp']=0
        if len(field)>1 and self.coefficients['temp']:
            step=x['step']
            good=ground_pairs(enc,x['lidar'][x['back'][:,1]].float(),step)[:,0]
            current=field[1:].permute(0,2,3,1)[good]
            counts['temp']=len(current)
            if len(current):
                with torch.no_grad():
                    prev=enc.warp_old(field[:-1].detach(),step[1:]).permute(0,2,3,1)[good]
                    target=projection(prev)
                terms['temp']=self.coefficients['temp']*F.l1_loss(projection(current),target)
        counts['writes']=sum(len(z) for _,_,z in x['plan'])
        counts['delayed']=sum(k>=0 for _,_,groups in x['plan'] for _,_,items in groups for _,_,k in items)
        counts['fresh']=sum(k<0 for _,_,groups in x['plan'] for _,_,items in groups for _,_,k in items)
        counts['spread']=float(field.detach().float().std((0,2,3)).mean())
        self.diagnostics=counts
        return terms
