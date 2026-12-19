"""Lane-query readout on the car-aligned 256 x 256 grid. No label, SD or future input."""
import torch
from torch import nn
from torch.nn import functional as F


class QueryRefinement(nn.Module):
    def __init__(self):
        super().__init__()
        # Each lane samples 7 cross-section points along its ordered centerline.
        # High frequency lateral contrast, a support mask, orientation and position along the curve.
        self.geometry = nn.Sequential(nn.Linear(7*21+64+3,64),nn.SiLU(),
                                      nn.Linear(64,32),nn.SiLU(),nn.Linear(32,6))
        self.entry = nn.Sequential(nn.Linear(7*21+64+2,48),nn.SiLU(),nn.Linear(48,24))
        self.exit = nn.Sequential(nn.Linear(7*21+64+2,48),nn.SiLU(),nn.Linear(48,24))
        self.links = nn.Sequential(nn.Linear(24*2+8,32),nn.SiLU(),nn.Linear(32,1))
        for layer in (self.geometry[-1],self.links[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer('lateral',torch.tensor([-.6,-.25,0.,.25,.6]),persistent=False)

    @staticmethod
    def sample(grid,points):
        # x is forward (row), y is right (column). Pixel centers use align_corners=False.
        uv=torch.stack((points[...,1]/16.,(points[...,0]-10.)/18.),-1)
        valid=(uv.abs()<=1.).all(-1,keepdim=True)
        features=F.grid_sample(grid,uv.flatten(2,3),align_corners=False)
        features=features.permute(0,2,3,1).unflatten(2,points.shape[2:4])
        return torch.cat((features*valid,valid.float()),-1).flatten(-2)

    def forward(self,g,native,bank):
        with torch.autocast(device_type=native.device.type,enabled=False):
            # Sampling positions are proposals. An edge loss cannot move the point corrections.
            c=g['center'].detach().float()
            tangent=F.normalize(torch.gradient(c,dim=2)[0],dim=-1,eps=.01)
            normal=torch.stack((-tangent[...,1],tangent[...,0]),-1)
            lateral=c.unsqueeze(-2)+normal.unsqueeze(-2)*self.lateral[:,None]
            locations=torch.cat((lateral,g['left'].detach().float().unsqueeze(-2),
                                 g['right'].detach().float().unsqueeze(-2)),dim=3)
            hi=torch.cat((native.float(),F.pixel_shuffle(bank[:,24:56].float(),4),
                          F.pixel_shuffle(bank[:,80:112].float(),4)),1)
            unit=F.group_norm(hi,hi.shape[1])
            sampled=self.sample(unit,locations)
            tokens=g['tokens'].float()
            keys=tokens[:,:,None,:].expand(-1,-1,c.shape[2],-1)
            local=torch.cat((sampled,keys,tangent),-1)
            progress=torch.linspace(-1,1,c.shape[2],device=c.device)[None,None,:,None].expand_as(c[...,:1])
            delta=self.geometry(torch.cat((local,progress),-1)).tanh().unflatten(-1,(3,2))
            # Bounded tangent/normal offsets for center and both boundaries.
            offset=.20*delta[...,0:1]*tangent.unsqueeze(3)+.38*delta[...,1:2]*normal.unsqueeze(3)
            adjusted={k:g[k].float()+offset[:,:,:,i] for i,k in enumerate(('center','left','right'))}
            a=self.exit(local[:,:,-2:].mean(2))
            b=self.entry(local[:,:,:2].mean(2))
            end=c[:,:,-1]
            start=c[:,:,0]
            def expand(v):
                return v[:,:,None,:].expand(-1,-1,c.shape[1],-1)
            gap=((start[:,None,:,:]-end[:,:,None,:])/6).clamp(-3,3)
            tail=expand(tangent[:,:,-1])
            head=expand(tangent[:,:,0]).transpose(1,2)
            relation=torch.cat((gap,tail,head,(head*tail).sum(-1,keepdim=True),
                                gap.norm(dim=-1,keepdim=True)),dim=-1)
            link=self.links(torch.cat((expand(a),expand(b).transpose(1,2),relation),-1)).squeeze(-1)
            result=dict(g,**adjusted,edges=g['edges'].float()+1.5*link.tanh())
            if not self.training:
                result.update(proposal=g['center'], prior_scores=g['edges'],
                              proposal_left=g['left'],proposal_right=g['right'])
            return result
