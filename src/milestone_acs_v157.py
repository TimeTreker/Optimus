"""Choose on internal roads only. No development, closed-loop or final hold data."""
import sys
import shutil
import hashlib
from pathlib import Path
from route_acs_v153 import atomic
from acs_native_data import read
from data_acs_v157 import OUT,WEB

MAX_PASS=6
MIN_PASS=3


def entry(g,k,name):
    a=g['regular'][k]
    r=dict(name=name,speed=a['speed'],ade=a['ade'])
    if 'queue' in g:
        q=g['queue'][k]
        t=g['traffic'][k]
        r.update(qspeed=q['speed'],qade=q['ade'],stop=f"{t['creep']}/{t['stop']}",
                 launch=f"{t['miss']}/{t['launch']}",creep=t['creep']/t['stop'],
                 miss=t['miss']/t['launch'],low=g['follow'][k]['long1'])
    return r


def criteria(r,base):
    # Relative changes on ordinary roads and on continuous following.
    def ratio(key):
        return r[key]/max(min(b[key] for b in base),1.e-6)
    ordinary=.5*(ratio('speed')+ratio('ade'))
    follow=(ratio('qspeed')+ratio('qade')+ratio('low'))/3
    balanced=.5*(r['creep']+r['miss'])
    limit=min(.5*(b['creep']+b['miss']) for b in base)
    good=(max(ratio('speed'),ratio('ade'))<=1.05 and max(ratio('qade'),ratio('qspeed'))<=1
          and balanced<limit and r['creep']<.2 and r['miss']<.2)
    return .5*ordinary+.5*follow+balanced,good


def run(n):
    rows=[]
    now=read(WEB/('tune-%02d.json'%n))['groups']
    for key,label in [('v155','V1.55'),('v156','V1.56')]:
        rows.append(entry(now,key,label))
    best=None
    incumbent=None
    for i in range(1,n+1):
        snap=read(WEB/('tune-%02d.json'%i))
        assert snap['complete']
        r=entry(snap['groups'],'v157',f'训练第 {i} 轮')
        r.update(number=i)
        rows.append(r)
        if i==1:continue
        score,good=criteria(r,rows[:2])
        r.update(score=score,passed=good)
        rank=(not good,score)
        if incumbent is None or rank<incumbent:
            incumbent=rank
            best=i
    passed=best is not None and not incumbent[0]
    plateau=best is not None and n-best>=2
    freeze=n>=MIN_PASS and (passed or plateau or n==MAX_PASS)
    info=dict(rows=rows,best=best,passed=passed,plateau=plateau,frozen=freeze,round=n)
    if freeze:
        src=OUT/('round-%02d.pt'%best)
        expected=read(WEB/('tune-%02d.json'%best))['weights']['v157']
        assert hashlib.sha256(src.read_bytes()).hexdigest()==expected
        target=OUT/'model.pt'
        if not target.exists():
            tmp=target.with_suffix('.partial')
            shutil.copyfile(src,tmp)
            tmp.replace(target)
        assert hashlib.sha256(target.read_bytes()).hexdigest()==expected
        info['weight']=expected
    atomic(WEB/'milestone.json',info)
    print('round',n,'best',best,'passed',passed,'frozen',freeze,rows[-1])


if __name__=='__main__':
    run(int(sys.argv[1]))
