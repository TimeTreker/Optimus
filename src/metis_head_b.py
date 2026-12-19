"""Frozen MetisBEV ablation. No SD, targets, trajectories or future queries in the forward path."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F


def grid(q):
    # Rows in the feature plane run forward, columns run right.
    return torch.stack([q[...,1]/16., (q[...,0]-10.)/18.],-1)


class PointDecoder(nn.Module):
    """Read all channels of both feature levels at 24 ordered locations per instance."""
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(72,64),nn.LayerNorm(64),nn.SiLU())
        self.position = nn.Parameter(torch.randn(24,64)*.035)
        self.keys = nn.Linear(64,64)
        self.query = nn.Linear(256,64)
        self.mix = nn.Linear(64+12*2,256)
        self.attention = nn.TransformerEncoderLayer(256,8,512,activation='gelu',dropout=0.,
                                                    batch_first=True,norm_first=True)
        self.update = nn.Sequential(nn.LayerNorm(256),nn.Linear(256,73))
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def forward(self, state, curves, shared, detail, subcells=None):
        b,n=state.shape[:2]
        center=curves[:,:,0]
        # Stop the sampler's coordinate gradient, keep the explicit residual path differentiable.
        samples=F.interpolate(center.detach().flatten(0,1).transpose(1,2),size=24,
                              mode='linear',align_corners=True).transpose(1,2).reshape(b,n,24,2)
        positions=grid(samples).float()
        values=[F.grid_sample(x.float(),positions,align_corners=False) for x in (shared,detail)]
        if subcells is not None:
            # Keep the original query grids at initialization and directly sample
            # the high-resolution residuals once they receive supervision.
            values=[v+F.grid_sample(f.float(),positions,align_corners=False)
                    for v,f in zip(values,subcells)]
        feature=self.local(torch.cat(values,1).permute(0,2,3,1))
        feature=feature+self.position.to(feature.dtype)
        key=self.keys(feature).reshape(b,n,24,8,8)
        query=self.query(state).reshape(b,n,1,8,8)
        weights=((query*key).sum(-1)*.35355339).softmax(2)
        context=(weights[...,None]*feature.reshape(b,n,24,8,8)).sum(2).reshape(b,n,64)
        state=self.attention(state+self.mix(torch.cat([context,grid(center).flatten(2)],-1)))
        correction=self.update(state).float()
        offset=correction[...,1:].reshape(b,n,3,12,2).tanh()*2.
        return state,curves+offset,correction[...,0]


class PointLaneHead(nn.Module):
    """Two re-sampling passes before any confidence threshold, including all weak queries."""
    def __init__(self,graph):
        super().__init__()
        self.coarse=deepcopy(graph)
        self.project=nn.Sequential(nn.Linear(64,256),nn.LayerNorm(256))
        self.stages=nn.ModuleList(PointDecoder() for _ in range(2))
        self.links=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,64))
        self.pair=nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.pair[-1].weight)
        nn.init.zeros_(self.pair[-1].bias)
        self.gain=nn.Parameter(torch.zeros(()))

    def forward(self,shared,detail,subcells=None,coarse_inputs=None):
        pred=self.coarse(*(coarse_inputs if coarse_inputs is not None else (shared,detail)))
        curves=torch.stack([pred[k].float() for k in ('center','left','right')],2)
        state=self.project(pred['tokens'])
        presence=pred['presence'].float()
        for layer in self.stages:
            state,curves,score=layer(state,curves,shared,detail,subcells)
            presence=presence+score
        center,left,right=curves.unbind(2)
        send,recv=self.links(state).chunk(2,-1)
        edges=pred['edges'].float()+self.gain*(send@recv.transpose(1,2)).float()/32**.5
        edges=edges+self.pair(self.coarse.endpoint_pairs(center)).squeeze(-1).float()
        return dict(center=center,left=left,right=right,presence=presence,edges=edges,query=state)


class ExpandedMetisBEV(nn.Module):
    """Spatial/temporal residual at the native 64 x 64 sensor detail scale.

    Four subcells per coarse location stay separate. A shared linear map per subcell
    produces 128 features, with coarse context and the native current/aligned detail.
    The existing interfaces are preserved to compare the exact same two decoders.
    """
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.Conv2d(48,64,3,padding=1),nn.SiLU(),nn.Conv2d(64,128,1))
        self.temporal_gate=nn.Linear(24,12)
        self.lift=nn.Linear(24,128)
        self.fine_out=nn.Linear(128,96)
        self.pool=nn.Linear(128,4)
        self.main_out=nn.Linear(128,48)
        for layer in (self.fine_out,self.main_out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,main,detail):
        b=main.shape[0]
        local=detail.permute(0,2,3,1)
        current,history=local.chunk(2,-1)
        gate=self.temporal_gate(local).sigmoid()
        z=self.lift(torch.cat([current,history*gate],-1))
        ctx=self.context(main).permute(0,2,3,1)
        x=F.silu(z.reshape(b,32,2,32,2,128)+ctx[:,:,None,:,None,:])
        x=x.reshape(b,64,64,128)
        main64=self.main_out(x).permute(0,3,1,2)
        sub=self.fine_out(x).reshape(b,64,64,24,4)
        mix=self.pool(x).softmax(-1)
        fine=(sub*mix[:,:,:,None,:]).sum(-1).permute(0,3,1,2)
        # The 128 grid is learned subpixel synthesis, with native detail only at 64.
        detail128=F.pixel_shuffle(sub.flatten(3).permute(0,3,1,2),2)
        return main+F.avg_pool2d(main64,2),detail+fine,(main64,detail128)


class ExpandedHead(nn.Module):
    def __init__(self,head):
        super().__init__()
        self.encoder=ExpandedMetisBEV()
        self.head=head

    def forward(self,main,detail):
        x,y,residuals=self.encoder(main,detail)
        if isinstance(self.head,PointLaneHead):
            return self.head(main,detail,residuals,coarse_inputs=(x,y))
        return self.head(x,y)
