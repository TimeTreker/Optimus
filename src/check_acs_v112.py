"""Compact review index plus independent verification of the exported masks."""
from acs_v111_review import ROOT,WEB,read,save,decode
from collections import Counter
from pathlib import Path
import numpy as np
from evaluate_acs_v112 import calc,area,NAMES,REF


def main():
    scores=read(WEB/'scores.json')
    rows=read(ROOT/'metrics.json')
    assert len(rows)==4751
    out=[]
    for r in rows:
        name=Path(r['tag'])/(str(r['index'])+'.json')
        ref={'quick':REF/'scaled4','train':REF/'training_replay/new','positive':WEB/'independent'}[r['split']]
        old=read(ref/name)
        d=read(WEB/'frames'/name)
        assert d['truth']==old['truth'] and d['base']==old['pred'] and d['frame']==r['frame']==old['frame']
        t,y,p=[decode(d[k]) for k in ('truth','fixed','base')]
        assert not ((t^y)&252).any()
        assert int((t!=y).sum())==r['edited']
        assert area(t,p)==r['area']
        if 'source' in d['history']:
            assert not r['fresh'] and d['history']['source']<r['frame'] and d['history']['age_us']<=225000
        if r['fresh']:assert d['change']['moving']==d['change']['local']
        for k in d['change']:
            if k!='base' and not d['change'][k]:
                assert r['counts'][k]==r['counts']['base']
                continue
            q=p.copy()
            ids=d['change'][k]
            if ids:q[ids]=(q[ids]&252)|2
            assert not ((p^q)&252).any()
            for label,gt in [('orig',t),('fixed',y)]:
                assert calc(gt,q,d['cells'])==r['counts'][k][label]
        meta={k:v for k,v in r.items() if k!='counts'}
        meta['counts']={k:v for k,v in r['counts'].items() if k=='base' or v!=r['counts']['base']}
        meta['low']=sum(z.get('raised',False) and z['h']<.4 for z in d['cells'])
        out.append(meta)
    save(WEB/'index.json',out)
    print('PASS 4751 paired frames, corrected/legacy labels, immutable road/boundary/divider, causal compensation')


if __name__=='__main__':main()
