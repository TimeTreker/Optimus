"""Full-resolution RGB refinement of traffic-light housings and visible lane paint."""

import torch
from torch import nn
from torch.nn import functional as F


RARE_CLASS_IDS=(6,14)
RARE_NAMES=('交通灯','道路标线')
SIGNAL_SUPPORT_MODES=('raw','lens','lens_and_housing','compact_lens')


def conv(input_channels,output_channels,*,stride=1,dilation=1):
    return nn.Sequential(nn.Conv2d(input_channels,output_channels,3,stride,padding=dilation,
                                  dilation=dilation,bias=False),
                         nn.BatchNorm2d(output_channels),nn.SiLU(inplace=True))


class RarePixelRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.detail=conv(3,10)
        self.mid=nn.Sequential(conv(10,16,stride=2),conv(16,16))
        self.context=nn.Sequential(conv(16,24,stride=2),conv(24,24,dilation=2),
                                   conv(24,24,dilation=3),conv(24,18))
        self.merge=nn.Sequential(conv(34,16),conv(16,12))
        self.score=nn.Conv2d(12,2,1)
        self.edge=nn.Conv2d(10,2,1)
        nn.init.constant_(self.score.bias,-2.)
        nn.init.zeros_(self.edge.bias)

    def forward(self,rgb):
        detail=self.detail(rgb)
        mid=self.mid(detail)
        context=F.interpolate(self.context(mid),size=mid.shape[-2:],mode='bilinear',align_corners=False)
        score=self.score(self.merge(torch.cat((mid,context),dim=1)))
        return F.interpolate(score,size=rgb.shape[-2:],mode='bilinear',align_corners=False)+self.edge(detail)


def signal_support(rgb,mode):
    """Limit traffic-light proposals to a local color and dark-housing cue in RGB."""
    if mode not in SIGNAL_SUPPORT_MODES[1:]:
        raise ValueError(f'Unsupported RGB signal cue: {mode}')
    r,g,b=(rgb[:,index:index+1] for index in range(3))
    red=(r>.40)&(r-g>.10)&(r-b>.10)
    green=(g>.37)&(g-r>.073)&(g-b>.065)
    amber=(r>.53)&(g>.39)&(r-b>.17)&(g-b>.105)&(r-g<.44)
    lamp=red|green|amber
    rows=torch.arange(rgb.shape[-2],device=rgb.device).view(1,1,-1,1)
    lamp &= rows < rgb.shape[-2]*.63
    gray=(r+g+b)/3.
    if mode in ('lens_and_housing','compact_lens'):
        darkness=F.avg_pool2d((gray<.48).float(),(9,5),stride=1,padding=(4,2))
        lamp &= darkness>=.28
    if mode=='compact_lens':
        color_density=F.avg_pool2d((red|green|amber).float(),(9,9),stride=1,padding=4)
        lamp &= color_density<=.34
    support=F.max_pool2d(lamp.float(),(1,9),stride=1,padding=(0,4))
    support=F.max_pool2d(support,(25,1),stride=1,padding=(12,0))>0
    if mode in ('lens_and_housing','compact_lens'):
        support &= (gray<.64)|lamp
    return support[:,0]


def restrict_signals(scores,rgb,mode):
    if mode=='raw':
        return scores
    signal=scores[:,0].masked_fill(~signal_support(rgb,mode),-25.)
    return torch.stack((signal,scores[:,1]),dim=1)


def refine_pixels(refiner,rgb,signal_refiner=None):
    scores=refiner(rgb)
    if signal_refiner is None:
        return scores
    return torch.stack((signal_refiner(rgb)[:,0],scores[:,1]),dim=1)


def blend_rare_logits(original, refined, thresholds):
    """Retain the original multiclass ranking and replace the two rare-class decisions."""
    updated=original.float().clone()
    classes=torch.tensor(RARE_CLASS_IDS,device=updated.device)
    updated[:,classes]=-torch.inf
    maximum=updated.amax(1,keepdim=True)
    cut=refined.new_tensor(thresholds).float().logit().view(1,len(RARE_CLASS_IDS),1,1)
    updated[:,classes]=maximum+refined.float()-cut
    return updated
