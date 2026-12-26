"""Build the V1.32 evaluation view using the same camera and BEV renderer as V1.31."""
from pathlib import Path

base=Path('acs_v131.html').read_text()
panel=Path('acs_v132_panel.html').read_text()
def chunk(start,end):
    i=base.index(start)
    return base[i:base.index(end,i)]

intro=base[:base.index('<section id="training"')].replace('V1.31 感知联合训练','V1.32 异步感知对照').replace(
    'Town15　/　V1.31','Town15　/　V1.32').replace('32847/" target="_blank">V1.17','32851/#training" target="_blank">V1.31')
intro=intro.replace('<span class="push filters">','<button id="older">下一帧无同帧点云</button><span class="push filters">')
intro=intro.replace('<div class="muted" id="note"', '<div class="clockRow" id="clockRow"></div><div class="muted" id="note"')
intro=intro.replace('双图从片段起点连续推理。','双图从片段起点连续推理。四路原图和投影均供离线核对，读取时可用的观测由时间条标明。')
common=chunk('const $=id','const label=')+chunk('const cohorts=', 'const checkpoints=')
viewer=chunk('let reports=', 'function cases(s,r){')
viewer=viewer.replace("stage.startsWith('full')?heldPair?.[stage.slice(4)]?.groups.all.cases:report.cases","report.examples.late?.rescue||report.examples.late?.bad?report.examples.late:report.cases")
viewer=viewer.replace("stage==='p34'||stage.startsWith('full')?'initial':($('lhs').value||'v17')", "($('lhs').value||'initial')")
viewer=viewer.replace("const loaded=custom?records.filter(r=>r.tag===tag):await get(root(stage)+'/'+tag+'/frames')",
    "const [loaded,clocks]=custom?[records.filter(r=>r.tag===tag),[]]:await Promise.all([get(root(stage)+'/'+tag+'/frames'),get('trial/clock/'+tag)])")
viewer=viewer.replace("data=loaded","data=loaded.map(r=>({...r,clock:clocks[r.index]||r.clock}))")
viewer=viewer.replace(chunk("    $('arrivalNote').textContent=", "    $('legend').innerHTML="), "    renderClock(r)\n")
viewer=viewer.replace("function uniqueCases(items)", "function uniqueCases(items,s)").replace("link('full'+o.split,o", "link(s,o")
viewer=viewer.replace("document.querySelectorAll('header a')", "document.querySelectorAll('header a[href^=\\\"#\\\"]')")
viewer=viewer.replace("const train=location.hash==='#training'", "const train=location.hash!=='#review'")
viewer=viewer.replace('    const aux=task', "    if(r.clock&&r.clock.frame!==r.frame)throw Error('观测时钟错位')\n    const aux=task")
events=chunk('function initEvents()', " $('driveSource').onchange")+chunk(" $('stage').onchange=", " $('run').onclick=compute")+chunk(" addEventListener('hashchange',tabs)",'let begun=false')
custom=chunk('function choices()', 'function initEvents()').replace(
    "catalog=await get(fullCatalog?'log/infer-all':'log/infer')", "catalog.addr=(await get('trial/endpoint')).addr")
custom=custom.replace('if(item.trained)', 'if(ac.signal.aborted)return; if(item.trained)')
events+=custom
prefix,js=panel.split('<!-- shared renderer -->')
intro=intro.replace('感知架构 ↗</a>','本轮架构 ↗</a><a href="trial/memory.html" target="_blank">记忆设计 ↗</a>')
Path('/trial/web/memory.html').write_text(Path('acs_v132_memory.html').read_text())
out=intro+prefix+common+viewer+events+js
assert 'function initEvents' in out and 'renderClock(r)' in out and out.count('id="training"')==1
Path('/trial/index.html').write_text(out)
