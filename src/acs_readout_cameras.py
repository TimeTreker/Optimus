"""Export only the synchronized reviews for the matched perception frames."""
from pathlib import Path
from acs_v12_labels import Stream
from acs_staged import ROOT,WEB,read
from acs_native_data import VIEWS


def export():
    out=Path('/results')/'cameras'
    entries={x['tag']:x for x in read(ROOT/'manifest.json')['dev']}
    n=0
    for tag in read(WEB/'groups-10k.json')['quick']:
        entry=entries[tag]
        seq=Stream(entry,0,supervise=False)
        d=out/tag
        d.mkdir(parents=True,exist_ok=True)
        for f in seq.steps:
            for name in VIEWS:
                src=Path(entry['folder'])/seq.files[f.index][name]
                dst=d/f'{f.frame}-{name}.jpg'
                if not dst.exists():
                    tmp=dst.with_suffix('.part')
                    tmp.write_bytes(src.read_bytes())
                    tmp.replace(dst)
            n+=1
    assert n==904
    print('Cameras ready',n,len(VIEWS))


if __name__=='__main__':export()
