"""Four matched training groups, independent road and surface review. Operates on frozen models."""
from pathlib import Path
from collections import Counter
import time
from acs_v12_review import png
from acs_v19 import load_model as load19
from acs_v19_review import reference
import torch
from acs_staged import ROOT,WEB,amp,read,save
from acs_v16 import load_model,attach
from acs_v12_labels import Stream
from acs_v12_review import tracks,map_score
from acs_v19_review import publish,Tape
from acs_road_metrics import evaluate,measures,check
from probe_acs_v19 import DEST,run as readout


def key(version,group):
    return version+('' if group==4 else f'-g{group}')


class Observer:
    def __init__(self,version,quick=False,group=4):
        self.version=version
        self.group=group
        self.key=key(version,group)
        self.areas={}
        self.quick=quick
        base=Path('/v18/web')
        path=base if version!='19' else WEB
        self.official=read(path/(f'floor-{group}.json' if version=='18' else f'group-{group:03d}-frames.json'))
        self.cases={c['frame'] for c in read(WEB/'audit.json')['cases']}
        self.rows=[]
        self.counts={}
        self.differences=Counter()
        self.tag=None

    def collect(self,net,out,raw,labels,tag):
        if self.tag!=tag:
            self.tag=tag
            self.tape=Tape()
        if self.version!='17':out=publish(net,out,raw,self.tape,self.version=='19')
        chart=(out['chart'].float()>=0).cpu().numpy()
        state=out['surface'].argmax(-1).cpu().numpy()
        for j,f in enumerate(raw[0]):
            ref=self.official[len(self.rows)]
            assert (tag,f.frame,f.index)==(ref['tag'],ref['frame'],ref['index'])
            old=ref['baseline' if self.version=='17' else 'stats']
            pred,links,_=tracks(net,out,j)
            s=Counter()
            map_score(s,pred,links,labels,j)
            for k in ('lanes','proposals','matches','half','correct','mislinks'):
                if old.get(k,0)!=s[k]:self.differences[k]+=1
            c=Counter()
            valid=bool(labels['valid'][j,0])
            maps=labels['maps'][j].numpy()
            if valid:
                y=labels['centers'][j,labels['mask'][j]].numpy()
                c=evaluate(chart[j],state[j],maps,labels['state'][j,0].numpy(),y,pred)
                ranges=['overall',tag]
                if tag=='dev-212' and f.frame in self.cases:ranges.append('loss34')
                for group in ranges:
                    counter=self.counts.setdefault(group,Counter())
                    counter.update(c)
                    counter.update(n=1)
            # Bitset for same-frame overlay. Keep predictions beyond the valid area unscored.
            bits=maps[:,1]+2*chart[j,:,0].astype('uint8')+4*maps[:,0]*int(valid)
            self.areas.setdefault(tag,{})[str(f.frame)]=dict(mask=png(bits),gt=c['roadgt'],pred=c['roadpred'],
                tp=c['roadtp'],union=c['roadunion'],valid=valid)
            self.rows.append(dict(tag=tag,frame=f.frame,index=f.index,counts=dict(c),lane=dict(s)))
        if not self.quick:
            save(DEST/'progress.json',dict(model=self.version,group=self.group,dev=len(self.rows),time=time.time()))

    def finish(self):
        results={k:dict(measures(v),n=v['n']) for k,v in self.counts.items()}
        if not self.quick:
            assert len(self.rows)==904 and results['overall']['n']==900 and results['loss34']['n']==34
            for tag,table in self.areas.items():
                save(DEST/f'area{self.key}-{tag}.json',table)
            save(DEST/('counts'+self.key+'.json'),self.rows)
            save(DEST/('model'+self.key+'.json'),dict(model=self.version,group=self.group,results=results,differences=dict(self.differences)))
        print('ROAD',self.key,len(self.rows),dict(self.differences),results['overall']['road'],flush=True)


@torch.inference_mode()
def evaluate_group(version,group):
    if version=='18':
        model,step=reference(group)
    else:
        parent=ROOT if version=='19' else Path('/v17')
        loader=load19 if version=='19' else load_model
        model,step,n=loader(parent/f'groups/group-{group:03d}.pt',True,'cuda')
        assert n==group*10000
    model.eval().requires_grad_(False)
    m=read(ROOT/'manifest.json')
    entries={e['tag']:e for e in m['dev']}
    observer=Observer(version,group=group)
    for tag in read(WEB/'groups-10k.json')['quick']:
        entry=entries[tag]
        clip=Stream(entry,0)
        state=None
        for a,b,(raw,_,_,_,labels) in clip.batches(n=10,learn=False):
            if (ROOT/'yield-request').exists():raise SystemExit(75)
            attach(entry,raw)
            with amp('cuda'):out=model(raw,state,auxiliary=True)
            state=out['state']
            observer.collect(model,out,raw,labels,tag)
            del out
    observer.finish()


def main():
    torch.set_num_threads(4)
    check()
    assert read(WEB/'live.json')['phase']=='done'
    # Compare the two shared-input checkpoints with the very same calibration split.
    jobs=[(v,g) for g in (4,1,2,3) for v in ('19','18','17')]
    for v,g in jobs:
        if (DEST/f'model{key(v,g)}.json').exists():continue
        save(DEST/'progress.json',dict(model=v,group=g,dev=0,time=time.time()))
        if g==4 and v in ('19','18'):
            for quick in (True,False):
                obs=Observer(v,quick)
                readout(v,quick,'cuda',obs)
                obs.finish()
            native=read(DEST/f'readout{v}'/'complete.json')['overall']['native']
            actual=read(DEST/f'model{v}.json')['results']['overall']
            for k in ('road','boundary','divider','free','occupied'):
                expect=actual['all'] if k in ('free','occupied') else actual
                assert abs(native[k]-expect[k])<1.e-8,(k,native[k],expect[k])
        else:
            evaluate_group(v,g)
        torch.cuda.empty_cache()
    assert all((DEST/f'model{key(v,g)}.json').is_file() for v,g in jobs)
    save(DEST/'progress.json',dict(model='done',dev=904,completed=len(jobs),time=time.time()))
    print('PASS spatial 4 x 3 x 904',flush=True)


if __name__=='__main__':
    main()
