"""Build a read-only label view for the evaluator without changing split membership."""
from pathlib import Path
import json

BASE=Path('/job/extended')
INDEX=Path('/trial/reference-index')
PUBLIC=Path('/trial/web')
def read(file):return json.loads(file.read_bytes())

def main():
    INDEX.mkdir(exist_ok=True)
    split=read(BASE/'plan.json')
    train={t for g in split['groups'] for t in g['tags']}
    held=set(split['reserved'])
    m=read(Path('/job/manifest.json'))
    dev={e['tag'] for e in m['dev']}
    db={e['tag']:e for e in m['train']}
    assert not (train&held or train&dev or held&dev)
    assert len(train)==1798 and len(dev)==43 and len(held)==12
    assert {f.stem for f in (BASE/'labels').glob('*.json')}==train|dev
    def link(t,path):
        dest=INDEX/(t+'.json')
        if dest.is_symlink():assert dest.resolve(strict=True)==path
        else:dest.symlink_to(path)
    for t in train|dev:link(t,BASE/'labels'/(t+'.json'))
    def evidence(row):
        # Only the replay renderer adds image-space pixel locations.
        return [{k:v for k,v in c.items() if k!='pixels'} for c in row['cells']]
    count=0
    paths={}
    for tag in sorted(held):
        file=next(p for root in ('/v130','/v117') if
            (p:=Path(root)/'holdout'/'labels'/(tag+'.json')).is_file())
        d=read(file)
        assert d['tag']==tag and d['sha']==db[tag]['sha'] and len(d['rows'])==db[tag]['n']
        for i,row in enumerate(d['rows']):
            ref=read(Path('/job/web/review/e45')/tag/f'{i}.json')
            assert ref['tag']==tag and ref['index']==row['i']==i
            assert all(ref[k]==row[k] for k in ('frame','valid'))
            assert evidence(ref)==evidence(row),(tag,i)
            count+=1
        paths[tag]=str(file)
        link(tag,file)
    assert count==3894 and {p.stem for p in INDEX.iterdir()}==train|dev|held
    tmp=PUBLIC/'references.tmp'
    tmp.write_text(json.dumps(dict(train=len(train),held_only=paths,dev=len(dev),frames_checked=count)))
    tmp.replace(PUBLIC/'references.json')
    print('REFERENCE PASS',len(train),len(dev),len(held),count)

if __name__=='__main__':main()
