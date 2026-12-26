"""Extend the immutable source packets to the rest of the fixed Town15 epoch."""
from multiprocessing import get_context
from pathlib import Path
import acs_v15_priors as p
from acs_native_data import ROOT,read,save,digest
from acs_shards import validate,grouped_order

WEB=ROOT/'web'
OLD=Path('/v15')


def run():
    m=read(ROOT/'manifest.json')
    index=validate(m,read(WEB/'groups-10k.json'))
    train,groups=grouped_order(m,index,1)
    assert index==read(OLD/'web/groups-10k.json')==read('/first/web/groups-10k.json')
    same=read(OLD/'catalog.json')
    assert same['manifest']==index['manifest'] and same['fields']==p.FIELDS
    assert digest(Path(p.__file__).read_bytes())==same['code']
    assert read(ROOT/'calibration.json')==read(OLD/'calibration.json')
    assert not (ROOT/'latest.pt').exists()
    p.roads=p.LocalRoads()
    assert p.roads.source==same['map']
    items=dict(same['items'])
    assert set(items)==set(groups[0]['tags']+[e['tag'] for e in m['dev']])
    for tag,info in items.items():
        data=(OLD/'packets'/(tag+'.npz')).read_bytes()
        assert digest(data)==info['packet']
        (p.PACK/(tag+'.npz')).write_bytes(data)
    tasks=[e for e in train if e['tag'] not in items]
    print('Retained',len(items),'remaining',len(tasks))
    with get_context('fork').Pool(18) as pool:
        for n,(tag,row) in enumerate(pool.imap_unordered(p.encode,tasks,chunksize=2),1):
            items[tag]=row
            if n%50==0:
                save(WEB/'preparing.json',dict(done=n,total=len(tasks)))
                print(n,len(tasks))
    summary={}
    for name,entries in [('train',train),('development',m['dev'])]:
        summary[name]={k:sum(items[e['tag']][k] for e in entries) for k in ('n','location','sd')}
        assert all(e['sha']==items[e['tag']]['sha'] and e['n']==items[e['tag']]['n'] for e in entries)
    assert summary['train']['n']==444877 and summary['development']['n']==9598
    save(ROOT/'catalog.json',dict(same,items=items,counts=summary))
    save(WEB/'coverage.json',summary)
    save(WEB/'preparing.json',dict(done=len(tasks),total=len(tasks)))
    print('COMPLETE',summary)


if __name__=='__main__':
    run()
