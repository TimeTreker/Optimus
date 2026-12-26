"""V1.17 frozen selective publication. Fit and model inputs are unchanged."""
import numpy as np
from acs_v112 import area_sum


def publish(v14,v15,v16,permissive,k,x,output,aux=True):
    # No label, road reference, location, absolute height or clip identifier.
    assert all((v<32).all() for v in (v14,v15,v16,permissive))
    out=v16.copy()
    if not len(k):return out
    confidence,margin=output.T
    if not aux:margin=np.zeros_like(margin)
    current=(v16[k]&3)==2
    before=(v15[k]&3)==2
    votes=area_sum(((v15&3)==2).astype(float),3)[k]
    # Do not cancel the rejection of a planar cell just because its neighbours
    # look occupied. Require local relief and a second spatial cue.
    relief=(x[:,3]>=.015)|(x[:,4]>=.04)
    accepted=(margin>=.15)|(((v14[k]&3)==2)&(votes>=3))
    keep=before&~current&((permissive[k]&3)==2)&relief&accepted
    out[k[keep]]=(out[k[keep]]&252)|2
    # The height *range* does not depend on the local zero of the plane.
    # A V1.16 proposal already passed its own confidence and support tests.
    exterior=(area_sum(((v16&4)>0).astype(float),3)[k]==0)&((v16[k]&8)==0)&(margin<.15)
    backed=(x[:,1]>=.18)&(x[:,6]>=1.09)&(confidence>=.82)
    discard=~before&current&exterior&~backed
    out[k[discard]]&=252
    return out
