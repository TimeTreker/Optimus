"""Add an interactive training review to an exported V7 replay without copying the maps.

Mount the V7 run at /run7 (read-only), and a new empty directory directly
under its viewer folder at /review. Run from the read-only src directory.
"""
import gzip
import json
import math
from pathlib import Path

RUN = Path('/run7')
OUT = Path('/review')


def read(name):
    return json.loads((RUN/name).read_text())


def build():
    training,metrics = read('training.json'),read('metrics.json')
    assert training['checkpoint']==metrics['checkpoint']
    assert training['manifest']==metrics['manifest']
    assert len(training['loss'])==training['epochs'] and all(math.isfinite(x) for x in training['loss'])
    html = (RUN/'viewer/index.html').read_text()
    assert read('export.json')['key'] in html
    assert len(list((RUN/'viewer').glob('map-*.js')))==50
    cases = []
    for clip,at,label in [(14,53,'恢复改善'),(21,85,'恢复退步'),(34,85,'上轮退步帧')]:
        with gzip.open(RUN/f'replay-{clip:02}.gz','rt') as f:
            row = json.load(f)[at]
        a,b = [row['block'][key] for key in ('guarded','shape')]
        def hits(graph):
            return sum(v['ref']>=0 for v in graph['lanes'])
        frame = next(v['frame'] for v in read('diagnosis.json')['frames']
                     if v['clip']==clip and v['at']==at)
        cases.append(dict(clip=clip,at=at,frame=frame,label=label,
                          lanes=hits(b)-hits(a),edges=b['hits']-a['hits']))
    payload = dict(training=training,cases=cases)
    section = Path('training_review_v7.html').read_text()
    style,body,script = section.split('<!-- split -->')
    def insert(marker,text):
        nonlocal html
        assert html.count(marker)==1,marker
        html = html.replace(marker,text)
    insert('</head>',style+'</head>')
    insert('<section id="cause">',body+'<section id="cause">')
    insert('<nav class="row">','<nav class="row"><a href="#training">训练曲线与恢复表现</a>')
    insert('<h1>遮挡恢复与实测融合</h1>','<h1>遮挡恢复 · 训练复查</h1>')
    insert('<section id="replay">','<section id="replay"><div class="row" id="casePicker"></div>')
    insert('el.src=data.clips[i].file',"el.src='../'+data.clips[i].file")
    insert('const first=events.find(filters.gain)??{i:0,at:9}','const first={i:14,at:53}')
    insert("draw('left',f.prev,f,'a');","markCase();draw('left',f.prev,f,'a');")
    insert("const query=new URLSearchParams",script.replace('/*reviewData*/null',json.dumps(payload,ensure_ascii=False))+
           "\nconst query=new URLSearchParams")
    insert('<button id="next">→</button>', '<button id="next">→</button><button id="cycle">循环恢复段</button>')
    insert('function stop(){clearInterval(playing);',"function stop(){clearInterval(playing);clearInterval(loopTimer);loopTimer=0;$('cycle').classList.remove('active');")
    insert('let frames=null,clip=-1','let loopTimer=0,frames=null,clip=-1')
    insert("if(playing)return stop()","if(playing)return stop()\n stop()")
    with (OUT/'index.html').open('x') as f:
        f.write(html)
    print('PASS',training['epochs'],'epochs, 50 clips, cases',cases)


if __name__=='__main__':
    build()
