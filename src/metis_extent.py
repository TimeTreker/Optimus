"""Wide spatial features shared by the core lane decoder and the auxiliary raster head."""
import torch
from torch import nn
from torch.nn import functional as F
from metis_native import losses as core_losses
from metis_extent_raster import CORE,SHAPE

ARMS={'crop':0.,'uniform':1.,'focus':.10}
CELLS=SHAPE[0]*SHAPE[1]
SCALE=.16


class ExtentBEV(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('core',torch.from_numpy(CORE.copy()),persistent=False)
        self.stem=nn.Conv2d(7,12,3,padding=1)
        self.global_pool=nn.Sequential(nn.Linear(12*10*8,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,24))
        self.dense=nn.Linear(12,2)
        self.point=nn.Linear(24,8)

    def forward(self,sensors,ids,cropped):
        # The crop control sees no outside input, including through the first convolution.
        x=sensors.float()/255.
        if cropped:
            x=x*self.core[None,:,:,None]
        f=F.silu(self.stem(x.permute(0,3,1,2))).permute(0,2,3,1)
        if cropped:
            f=f*self.core[None,:,:,None]
        pooled=f.reshape(len(f),10,5,8,6,12).mean((2,4))
        global_context=self.global_pool(pooled.flatten(1))
        logits=self.dense(f)
        safe=ids.clamp_min(0)
        point=f.reshape(-1,12)[safe]*(ids>=0).unsqueeze(-1)
        local=F.silu(self.point(point.flatten(-2)))
        # Each of the two sets of points can only reference a single causal source.
        anchor=ids.amax(1)
        context=global_context[anchor.clamp_min(0)//CELLS]*(anchor>=0).unsqueeze(-1)
        return local,context,logits


class ExtentModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bev=ExtentBEV()
        self.geometry=nn.Sequential(nn.Linear(96+96+48+25,128),nn.LayerNorm(128),nn.SiLU(),
                                    nn.Linear(128,80),nn.SiLU())
        self.refine=nn.Linear(80,25)
        self.local=nn.Linear(8,2)
        self.relation=nn.Sequential(nn.Linear(80*2+27+1,64),nn.SiLU(),nn.Linear(64,1))
        for m in (self.refine,self.local,self.relation[-1]):
            nn.init.normal_(m.weight,std=.001)
            nn.init.zeros_(m.bias)

    def forward(self,b,cropped=False):
        local,context,logits=self.bev(b['grid'],b['ids'],cropped)
        feature=torch.cat([b['h'].float(),local.flatten(1),context.flatten(1),
                           b['base'].flatten(1),b['conf'][:,None]],1)
        hidden=self.geometry(feature)
        update=self.refine(hidden)
        shift=(update[:,:24].reshape(-1,12,2)+self.local(local)).tanh()
        q=b['base']+shift*shift.new_tensor([1.5,.7])
        a,c=b['pair'][:,:2].long().T
        edge=self.relation(torch.cat([hidden[a],hidden[c],b['r'].float(),b['edge'][:,None]],1))
        return (q,b['conf']+update[:,24],b['edge']+edge[:,0]),logits


def spatial_loss(logits,target,core):
    # Area-normalized region means. The far coefficient cannot change core normalization.
    pos=logits.new_tensor([5.,24.])
    value=F.binary_cross_entropy_with_logits(logits,target.float(),pos_weight=pos,reduction='none')
    avg=value.mean((0,3))
    return torch.stack([avg[core].mean(),avg[~core].mean()])


def objective(net,b,arm):
    preds,dense=net(b,arm=='crop')
    values=core_losses(preds,b['y'],b['z'],b['r'])
    spatial=spatial_loss(dense,b['labels'],net.bev.core)
    # Every instance, confidence and directed edge term is exclusively from the core.
    weights=values.new_tensor([1.,.10,.22,SCALE,SCALE*ARMS[arm]])
    terms=torch.cat([values,spatial])
    return terms@weights,terms
