"""Separate near/far-from-earlier-route results. Offline coverage mask never enters the model."""
from collections import Counter
from evaluate_acs_v130 import WEB,ROOT,read,save,decode,MODELS,rates,calc
import numpy as np

def run():
    lock=read(ROOT/'holdout/lock.json')
    results={}
    for split,folder in [('blind','g4'),('stress','stress')]:
        db=WEB/'review'/folder
        recorded=read(db/(split+'.json'))
        scores={part:{n:Counter() for n in MODELS} for part in ('all','unseen','overlap')}
        changes=Counter()
        for info in lock['entries']:
            tag=info['tag']
            held=set(info['separate'])
            for r in read(db/tag/'frames.json'):
                if not r['valid']:continue
                i=r['index']
                kind='unseen' if i in held else 'overlap'
                for n,c in r['scores'].items():
                    scores['all'][n].update(c)
                    scores[kind][n].update(c)
                d=read(db/tag/f'{i}.json')
                old=read(WEB/'blind'/tag/f'{i}.json')
                assert old['frame']==d['frame'] and old['fixed']==d['fixed']
                if split=='stress':assert not d['fresh']
                t=decode(d['fixed'])
                m=decode(d['masks']['v17'])
                p=decode(d['masks'].get('v30',d['masks']['v17']))
                assert not ((m^p)&28).any()
                assert not (((m&3)==2)&((p&3)!=2)).any()
                assert not (((m&3)!=1)&((p&3)==1)).any()
                valid=((t&32)>0)&((t&3)>0)
                for n,mask in [('v17',m),('v30',p)]:
                    z=calc(t,mask,d['cells'])
                    assert all(z[key]==r['scores'][n][key] for key in ('hit','fp','bad','raised_hit','raised_bad','f_hit','f_union'))
                for key,op in [('add',((p&3)==2)&((m&3)!=2)),('withdraw',((p&3)==0)&((m&3)==1))]:
                    for type_id,name in enumerate(['unscored','free','occupied','offroad']):
                        changes[key+'_'+name]+=int((op&(~valid if type_id==0 else valid&((t&3)==type_id))).sum())
        assert scores['all']==recorded['groups']['all']
        results[split]=dict(groups=scores,changes=changes)
        print(split,changes)
        for part in ['all','unseen','overlap']:
            print(part,[(n,[v[k] for k in 'n raised raised_hit raised_bad bad hit fp long'.split()]) for n,v in scores[part].items() if n in ('v17','v30')])
    save(WEB/'coverage-130.json',results)


if __name__=='__main__':run()
