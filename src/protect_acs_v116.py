"""Coverage-preserving publication variant. No training changes or scene-specific branches."""
import numpy as np
from acs_v116 import dilate,K3


def protect(base,candidate):
    road=(base&4)>0
    old=(base&8)>0
    new=(candidate&8)>0
    # When a low surface is next to a raised return, only allow a retraction
    # inside or immediately adjacent to the estimated road. No map labels.
    remove=((base&3)==2)&((candidate&3)==0)
    restore=remove&~dilate(road,K3)
    out=candidate.copy()
    out[restore]=(out[restore]&252)|2
    # Certify every removed point against the SAME retained mask. Testing
    # each removal independently would miss simultaneous thinning failures.
    # Removing a pixel can affect only its cross footprint on this lattice.
    exposed=dilate(old)&~dilate(new)
    trim=old&~new&~dilate(exposed)
    revised=(old&~trim)|new
    assert not (dilate(old)&~dilate(revised)).any()
    out=(out&247)|(revised.astype('u1')*8)
    return out
