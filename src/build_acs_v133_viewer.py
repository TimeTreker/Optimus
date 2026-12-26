"""Build the V1.33 evaluation view using the same camera and BEV renderer as V1.31."""
from pathlib import Path

base=Path('acs_v131.html').read_text()
panel=Path('acs_v133_panel.html').read_text()
def chunk(start,end):
    i=base.index(start)
    return base[i:base.index(end,i)]

intro=base[:base.index('<section id="training"')].replace('V1.31 感知联合训练','V1.33 异步空间记忆').replace(
    'Town15　/　V1.31','Town15　/　V1.33').replace('32847/" target="_blank">V1.17','32851/#training" target="_blank">V1.31')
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
intro=intro.replace('href="log/architecture.svg"','href="trial/architecture.svg"').replace('感知架构 ↗</a>','本轮架构 ↗</a><a href="trial/memory.html" target="_blank">记忆设计 ↗</a>')
Path('/trial/web/memory.html').write_text(Path('acs_v133_memory.html').read_text())
import shutil
public=Path('/trial/web')
for item in ['audit-0.json']:
    shutil.copyfile(Path('/previous')/item,public/item)
shutil.copytree('/previous/clock',public/'clock',dirs_exist_ok=True)
shutil.copyfile('/design/optimus-system-v1.33.svg',public/'architecture.svg')
intro=intro.replace('<option value="state">原始预测</option>', '''<option value="state">原始预测</option>
<optgroup label="V1.33 空间记忆 · 右图"><option value="dynamic">动态占用</option><option value="static">静态占用</option><option value="unresolved">运动未判定</option><option value="movable">可移动类别</option><option value="voxel">占用高度层</option><option value="slow">静态记忆年龄</option><option value="elements">交通要素</option><option value="axis">道路方向</option><option value="links">端点出口方向</option><option value="t1">未来占用 · 1 秒</option><option value="t2">未来占用 · 2 秒</option><option value="t3">未来占用 · 3 秒</option><option value="t4">未来占用 · 4 秒</option></optgroup>''')
viewer=viewer.replace('const aux=task',"""const extended=!!d.layers?.[task]
    const aux=task""").replace('const special=aux?',"""const special=extended?{joint:d.layers[task]}:aux?""").replace("special[lb]||special.v17","extended?special.joint:(special[lb]||special.v17)")
viewer=viewer.replace("const wide=$('wide').checked,k=$('task').value", """const task=$('task').value,ext=!['inside','occ','free','road','boundary','divider','state','height','conflict'].includes(task)
 const wide=$('wide').checked,k=ext?'state':task""")
viewer=viewer.replace('    im.data.set([...color',"""    if(ext&&id==='b'){
      const v=special?.[off]||0,u=v/255
      color=[14,28,44]
      if(task==='slow')color=v?[Math.round(56+170*u),Math.round(210-82*u),220]:color
      else if(task==='voxel')color=v?[Math.round(55+26*Math.floor(Math.log2(v))),175,Math.round(222-20*Math.floor(Math.log2(v)))]:color
      else if(task==='elements')color=v&4?[255,99,130]:v&2?[255,198,72]:v&8?[75,203,237]:v&1?[177,156,255]:color
      else if(['axis','links'].includes(task))color=v?[[81,225,198],[68,190,233],[90,138,246],[163,146,240],[235,133,194],[249,128,114],[250,188,103],[191,212,111]][Math.floor(Math.log2(v))]:color
      else color=[Math.round(14+240*u),Math.round(28+160*u),Math.round(44+39*u)]
    }
    im.data.set([...color""")
viewer=viewer.replace("    $('time').value=i;", """    if(extended){
      $('right').textContent=label('joint',stage)+' · '+$('task').selectedOptions[0].text
      $('left').textContent+=' · 原始状态'
      const tip={slow:'青 → 紫 · 最近视野或回波支持至今 0–12 秒',elements:'紫 · 分隔标线　黄 · 停止线　红 · 信号位置　蓝 · 人行横道',voxel:'青 → 黄 · 最高预测占用层，8 层，按车体高度划分',axis:'按方向着色 · 青前 蓝左 粉后 黄右',links:'按端点出口着色 · 青前 蓝左 粉后 黄右'}
      $('legend').textContent='左图显示原始状态　/　右图 '+(tip[task]||'深蓝 → 亮橙 · 模型概率 0–1')
    }
    $('time').value=i;""")
viewer=viewer.replace("    const target=new Uint8ClampedArray(t.length)", """    if(extended){
      const a=d.sd_review
      $('bm').textContent=a?'SD 方向复核 · 分块 '+a.tile+' · 差 '+fmt(a.deg,1)+'° · 支持 '+fmt(a.support,2):'无可比分块'
    }
    const target=new Uint8ClampedArray(t.length)""")
viewer=viewer.replace("cursor=i\n const token=++key,r=data[i],[la,lb]=choose(),task=$('task').value", """cursor=i
 const task=$('task').value
 const extraLayer=['dynamic','static','movable','unresolved','slow','axis','links','voxel','elements','t1','t2','t3','t4'].includes(task)
 $('rhs').disabled=extraLayer
 if(extraLayer)$('rhs').value='joint'
 const token=++key,r=data[i],[la,lb]=choose()""")
if all((public/name).is_file() for name in ('report-45.json','forecast-check.json')):
    (public/'results.html').write_text(Path('acs_v133_results.html').read_text())
    intro=intro.replace('<a href="trial/architecture.svg"', '<a href="trial/results.html">全量报告</a><a href="trial/architecture.svg"')
out=intro+prefix+common+viewer+events+js
assert 'function initEvents' in out and 'renderClock(r)' in out and out.count('id="training"')==1
Path('/trial/index.html').write_text(out)
