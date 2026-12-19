'use strict';
const $=s=>document.getElementById(s), query=new URLSearchParams(location.search);
const q=(k,f)=>query.get(k)||f, fmt=n=>n.toLocaleString('en-US'), pct=n=>(100*n).toFixed(2)+'%';
const edge=n=>n==null?'—':n.toFixed(2)+'%', diff=(a,b)=>((b-a)>0?'+':'')+Number((b-a).toFixed(2));
const palette=['#98caff','#ffbd6b','#49e1c9'],cache=new Map();
const arms=['fixed','gated'], get=async path=>{
 const r=await fetch(path,{cache:'no-store'});return r.ok?await r.json():null
};
let audit,triad;
let armname='独立细节 · 门控初版';
let tab=q('tab','replay'), stage=q('view','bank')==='head'?2:0, data,group=[],row,img,index=0,token=0,timer,playing=false;
let view={x:128,y:128,z:1},mouse,drag,lastStates;
const footer=document.querySelector('footer');
const mode=()=>$('source').value;
const err=e=>{$('live').textContent='读取失败 · '+e.message;pause();console.error(e)};
function switchTab(t){
 tab=['train','stats'].includes(t)?t:'replay';pause();
 for(const k of ['train','stats','replay'])$(k).classList.toggle('sel',k===tab);
 $('waiting').hidden=!!data||tab==='train';
 $('review').hidden=footer.hidden=tab!=='replay'||!data;
 $('training').hidden=tab!=='train';$('metrics').hidden=tab!=='stats'||!data;
 if(tab==='train'&&lastStates)chart(lastStates);
}
function chart(states){
 const c=$('chart'),w=c.clientWidth;if(!w)return;
 const h=250;c.width=2*w;c.height=2*h;const ctx=c.getContext('2d');ctx.scale(2,2);
 const all=states.flatMap(s=>s?.curve||[]);if(!all.length)return;
 const low=Math.min(...all.map(a=>a[0])),high=Math.max(low+1,...all.map(a=>a[0])),max=Math.max(.1,...all.map(a=>a[1]))*1.04;
 const X=i=>42+(w-98)*(i-low)/(high-low),Y=v=>h-25-(h-45)*v/max;
 ctx.fillStyle='#9eb1ca';ctx.font='12px system-ui';
 for(let i=0;i<=4;i++){
  const v=max*i/4,step=Math.round(low+(high-low)*i/4);ctx.fillText(v.toFixed(2),2,Y(v)+4);
  ctx.fillText(fmt(step),X(step)-16,h-4);ctx.strokeStyle='#243950';ctx.beginPath();ctx.moveTo(42,Y(v));ctx.lineTo(w-25,Y(v));ctx.stroke()
 }
 states.forEach((s,i)=>{ctx.beginPath();ctx.strokeStyle=palette[i+1];ctx.lineWidth=2;
 for(const [t,v] of s?.curve||[])ctx.lineTo(X(t),Y(v));ctx.stroke()})
}
function training(states,spec,pilots){
 lastStates=states;
 const protectedArm=spec.arm==='protected';
 armname=protectedArm?'独立细节 · 零初始化门控':'独立细节 · 门控初版';
 $('armname').textContent=armname;
 $('armnote').textContent=protectedArm?'零初始化版保留原有相加路径，细节与共享特征分别叠加可学习的修正。每项修正用 0.1 × tanh 限幅，初始化为零。':'门控初版让细节权重直接参与已有的相加路径，并向共享特征和细节特征注入可学习的修正。';
 $('peer').textContent=protectedArm?'门控初版 ↗':'零初始化版 ↗';
 $('peer').hidden=!['32787','32788','8000'].includes(location.port);
 $('peer').href='http://127.0.0.1:'+(protectedArm?'32787':'32788')+'/'+(row?'?clip='+row.tag+'&at='+row.index:'');
 const phases={sample:'路口抽查',train:'训练中',switch:'保存断点',dev:'全开发集验证',paired:'配对训练完成',done:'完成'};
 const latest=states[1];
 $('live').textContent=latest?'●　门控组 · '+fmt(latest.steps)+' 步　'+(phases[latest.phase]||latest.phase):'读取训练记录';
 $('base').textContent='同一起点 · '+fmt(spec.start)+' 步';
 $('run').innerHTML=states.map((s,i)=>{
  if(!s)return '<p>读取训练记录…</p>';
  return '<div class="card box"><h3 class="'+(i?'new':'old')+'">'+(i?armname:'固定相加')+'　'+(phases[s.phase]||s.phase)+'</h3><b>'+fmt(s.steps)+'</b> 步　'+s.device.toUpperCase()+'　'+s.speed.toFixed(2)+' 帧/秒<p>第 '+s.epoch+' 轮　'+fmt(s.frames)+' / '+fmt(s.total)+' 帧　·　'+s.clip+'</p><small>可训练参数 '+fmt(pilots[i].trainable)+'　·　通过梯度检查 '+Object.keys(pilots[i].groups).length+' 组</small></div>'
 }).join('');
 $('spec').textContent='两组从第 '+fmt(spec.start)+' 步复制相同权重、优化器状态、数据位置与历史记忆。在相同的 '+spec.windows.length+' 批、'+spec.windows.reduce((v,x)=>v+x[2]-x[1],0)+' 帧上整模续训，冻结第 '+fmt(spec.end)+' 步进行配对比较。';
 $('trainNote').textContent='曲线展示各自最近的更新。若门控组已继续运行，配对报告仍固定在上述步数。';
 $('history').innerHTML=states.map((s,i)=>{
  if(!s)return '';
  const samples=[(s.samples||[]).at(-1),(s.history||[]).at(-1)].filter(Boolean);
  return samples.map(r=>'<tr><td class="'+(i?'new':'old')+'">'+(i?armname:'固定相加')+'</td><td>'+fmt(r.step)+'</td><td>'+fmt(r.n)+'</td><td>'+pct(r.fused.f1)+'</td><td>'+r.fused.half+' / '+r.fused.target_lanes+'</td><td>'+pct(r.fused.successor_recall)+'</td></tr>').join('')
 }).join('');
 if(tab==='train')chart(states)
}
function summary(){
 const [a,b]=data.summary[mode()], [x,y]=data.metrics.slice(stage,stage+2).map(z=>z[0]);
 function tile(label,u,v,foot,unit='',scale=1){
  const d=(v-u)*scale;
  return '<div class="score card"><h3>'+label+'</h3><div class="row"><span class="old">'+(unit?pct(u*scale/100):fmt(u))+'</span> → <span class="new">'+(unit?pct(v*scale/100):fmt(v))+'</span><span class="delta right '+(d<0?'down':d===0?'same':'')+'">'+diff(u*scale,v*scale)+unit+'</span></div><small>'+foot+'</small></div>'
 }
 $('scores').innerHTML=tile((stage?'输出头输入':'时序细节')+' · 强边缘 F1',x.f1,y.f1,'RGB 误差　'+x.mae.toFixed(2)+' → '+y.mae.toFixed(2),' 个百分点')+
  tile('车道半米命中',a.half,b.half,'共 '+fmt(a.target_lanes)+' 条参考车道　·　车道 F1　'+pct(a.f1)+' → '+pct(b.f1))+
  tile('有向连接召回',a.successor_recall,b.successor_recall,a.true_edges+' → '+b.true_edges+' 条正确　/　'+a.target_edges+' 条参考连接',' 个百分点',100);
 $('bank').classList.toggle('sel',!stage);$('head').classList.toggle('sel',!!stage);
 $('headline').textContent='第 '+fmt(data.spec.end)+' 步 · 8 段 192 帧 · '+data.marked+' 帧有可评分强边缘';
}
function tables(){
 function table(id,caption,cols,rows){
  $(id).innerHTML='<h3>'+caption+'</h3><table><thead><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
 }
 const label=i=>i%2?'<b class="new">门控</b>':'<b class="old">固定</b>';
 table('table','车道与拓扑 · 相同解码阈值',['输出','车道 F1','半米命中','正确连接','连接召回','发布连接','已知误接','重复车道'],
 ['direct','fused'].flatMap(k=>data.summary[k].map((m,i)=>[(k==='direct'?'当前实测 ':'地图融合 ')+label(i),pct(m.f1),m.half+' / '+m.target_lanes,m.true_edges+' / '+m.target_edges,pct(m.successor_recall),m.edges,m.fp_known,m.repeated])));
 table('images','俯视重建 · 对照三档边缘阈值',['读取位置','强边缘 F1 · 12','F1 · 8','F1 · 4','梯度相关','RGB 误差','解码器参数'],
 data.metrics.map(([a,b,c],i)=>[(i<2?'时序细节 ':'输出头输入 ')+label(i),edge(a.f1),edge(c.f1),edge(b.f1),a.corr?.toFixed(4),a.mae.toFixed(3),fmt(data.probes[i%2][Math.floor(i/2)].params)]));
 table('segments','逐段复查 · 固定相加 → 门控融合',['开发片段','边缘 F1 · 时序细节','车道 F1 · 地图融合','半米命中','正确连接','连接召回'],
 data.clips.map(r=>{const [a,b]=r.fused;return ['<button data-clip="'+r.tag+'">'+r.tag+' ↗</button>',edge(r.metrics[0].f1)+' → '+edge(r.metrics[1].f1),pct(a.f1)+' → '+pct(b.f1),a.half+' → '+b.half,a.true_edges+' → '+b.true_edges,a.target_edges?pct(a.successor_recall)+' → '+pct(b.successor_recall):'— 无参考连接']}));
 if(triad){
  $('triad').hidden=false;
  const variants=triad.variants;
  const names={fixed:'固定相加',gated:'门控初版',protected:'零初始化门控'};
  table('triad','三组同起点、同批次 · 地图融合输出',['结构','时序边缘 F1','适配后 F1','车道 F1','半米命中','正确连接','连接召回'],
   Object.entries(variants).map(([k,v])=>[names[k],edge(v.bank.f1),edge(v.head.f1),pct(v.fused.f1),v.fused.half,v.fused.true_edges,pct(v.fused.successor_recall)]));
  const p=variants.protected, explain=v=>v.up+' 帧增加（+'+v.plus+'），'+v.down+' 帧减少（−'+v.minus+'）';
  $('triad').insertAdjacentHTML('beforeend','<p>零初始化门控对比固定相加，半米命中有 '+explain(p.half)+'。正确连接有 '+explain(p.true_edges)+'。其余帧计数持平。</p>')
 }
 if(audit){
  const names={normal:'全部开启',noHigh:'关闭 256 细节',unitGates:'门控倍率固定为 1',noBranch:'旁路新增模块'};
  $('ablation').hidden=false;
  table('ablation','固定已训练权重 · dev-308 路口 24 帧',['读取方式','车道 F1','半米命中','正确连接','连接召回','候选平均位移'],
    Object.entries(audit.results).map(([k,v])=>[names[k],pct(v.f1),v.half,v.true_edges,pct(v.successor_recall),v.meanShift.toFixed(4)+' m']));
  $('ablation').insertAdjacentHTML('beforeend','<p>每次只改一处，重新计算该窗口的历史。位移对比开启全部模块时相同查询、相同位置的车道点，包含未发布的候选。仅用于诊断此路口。</p>')
 }
 const edits=data.rows.filter(r=>r.fused[0].counts.true_edges!==r.fused[1].counts.true_edges);
 const jumpLink=r=>'?clip='+r.tag+'&at='+r.index+'&lanes=1&links=1&overlay=1';
 table('changed','正确连接数发生变化的帧 · 地图融合',['片段','帧号','半米命中','正确连接','参考连接','变化'],
 edits.map(r=>{
  const [a,b]=r.fused.map(g=>g.counts);
  return [r.tag,'<a href="'+jumpLink(r)+'">'+r.frame+' ↗</a>',a.half+' → '+b.half,a.true_edges+' → '+b.true_edges,a.target_edges,
   '<b class="'+(b.true_edges>a.true_edges?'new':'old')+'">'+diff(a.true_edges,b.true_edges)+'</b>']
 }));
 for(const btn of document.querySelectorAll('[data-clip]'))btn.onclick=()=>{switchTab('replay');change(btn.dataset.clip)}
}

function drawGraph(ctx,g,color,ref=false){
 const map=new Map(g.lanes.map(o=>[o.id,o.p]));
 const xy=p=>[((p[1]+16)*8-view.x)*3*view.z+384,((28-p[0])*256/36-view.y)*3.375*view.z+432];
 function path(points,arrow,width){
  const pts=points.map(xy);
  ctx.beginPath();for(const p of pts)ctx.lineTo(...p);
  ctx.lineWidth=width;ctx.stroke();
  if(arrow){
   let i=Math.floor(pts.length/2),[x,y]=pts[i],[u,v]=pts[i-1],a=Math.atan2(y-v,x-u);
   ctx.save();ctx.translate(x,y);ctx.rotate(a);ctx.beginPath();ctx.moveTo(8,0);ctx.lineTo(-6,-5);ctx.lineTo(-6,5);ctx.closePath();ctx.fill();ctx.restore()
  }
 }
 ctx.save();ctx.lineJoin='round';ctx.lineCap='round';ctx.strokeStyle=ctx.fillStyle=color;
 if(ref)ctx.setLineDash([8,7]);
 if($('lanes').checked||ref)for(const pts of map.values())path(pts,!ref,ref?2.1:3.4);
 if($('links').checked&&!ref){
  ctx.strokeStyle=ctx.fillStyle='#e0a5ff';ctx.setLineDash([6,5]);
  for(const [a,b] of g.edges)path([map.get(a).at(-1),map.get(b)[0]],true,2.2)
 }
 ctx.restore()
}
function paint(){
 if(!img||!row)return;
 const size=256/view.z;
 for(let j=0;j<3;j++){
  const c=$('p'+j),ctx=c.getContext('2d'),x=view.x-size/2,y=view.y-size/2;
  ctx.clearRect(0,0,768,864);ctx.imageSmoothingEnabled=view.z<1.8;
  ctx.drawImage(img,(j?stage+j:0)*256+x,y,size,size,0,0,768,864);
  if(j&&$('overlay').checked)drawGraph(ctx,row.truth,palette[0],true);
  drawGraph(ctx,j?row[mode()][j-1]:row.truth,palette[j]);
  c.dataset.frame=row.frame;
  if(mouse){
   const [u,v]=mouse;ctx.strokeStyle='#f7feffd4';ctx.lineWidth=1.5;
   ctx.beginPath();ctx.moveTo(u*768,0);ctx.lineTo(u*768,864);ctx.moveTo(0,v*864);ctx.lineTo(768,v*864);ctx.stroke()
  }
 }
 $('where').textContent=mouse?'前向 '+(28-(view.y+(mouse[1]-.5)*size)*36/256).toFixed(2)+' m　右向 '+((view.x+(mouse[0]-.5)*size)/8-16).toFixed(2)+' m':'同步视野 '+view.z.toFixed(1)+'×'
}
function reset(){view={x:128,y:128,z:1};mouse=null;drag=null;paint()}
function interact(c){
 const pos=e=>{const b=c.getBoundingClientRect();return [(e.clientX-b.x)/b.width,(e.clientY-b.y)/b.height]};
 function clamp(){for(const k of ['x','y'])view[k]=Math.max(128/view.z,Math.min(256-128/view.z,view[k]));paint()}
 c.onwheel=e=>{
  e.preventDefault();mouse=pos(e);const z=Math.max(1,Math.min(7,view.z*Math.exp(-e.deltaY*.0018)));
  view.x+=(mouse[0]-.5)*256*(1/view.z-1/z);view.y+=(mouse[1]-.5)*256*(1/view.z-1/z);view.z=z;clamp()
 };
 c.onpointerdown=e=>{drag={p:pos(e),...view};c.setPointerCapture(e.pointerId)};
 c.onpointermove=e=>{mouse=pos(e);if(drag){view.x=drag.x+(drag.p[0]-mouse[0])*256/view.z;view.y=drag.y+(drag.p[1]-mouse[1])*256/view.z}clamp()};
 c.onlostpointercapture=()=>{drag=null};c.onpointerleave=()=>{mouse=null;paint()};c.ondblclick=reset
}
function details(){
 if(!row)return;
 $('peer').search='?clip='+row.tag+'&at='+row.index+'&view='+(stage?'head':'bank')+'&source='+mode();
 $('stamp').textContent=row.tag+'　·　帧 '+row.frame+'　·　'+row.time.toFixed(3)+' s';
 $('coverage').textContent='可见 '+row.coverage.toFixed(1)+'%';
 $('sensors').href='http://127.0.0.1:32785/?clip='+row.tag+'&at='+row.index+'&layers=cloud&scene=top&points=both';
 $('m0').textContent='参考车道 '+row.truth.lanes.length+' 条　·　有向连接 '+row.truth.edges.length+' 条';
 for(let i=0;i<2;i++){
  const m=row.metrics[stage+i],cnt=row[mode()][i].counts;
  $('s'+(1+i)).textContent='边缘 F1　'+edge(m.f1)+'　·　误差 '+m.mae.toFixed(1);
  $('m'+(1+i)).textContent='半米命中 '+cnt.half+'　·　正确连接 '+cnt.true_edges+'　·　发布车道 '+cnt.pred+' 条'
 }
 const [a,b]=row[mode()].map(g=>g.counts);
 $('note').textContent='本帧变化　半米命中 '+diff(a.half,b.half)+'　·　正确连接 '+diff(a.true_edges,b.true_edges)+'　｜　门控平均倍率　压缩 '+row.gate[0].toFixed(4)+' ×　原生 '+row.gate[1].toFixed(4)+' ×';
 $('sec').textContent=(row.time-group[0].time).toFixed(2)+' s';
 $('slider').value=index;$('count').textContent=(index+1)+' / '+group.length;
 paint()
}
function pause(){clearTimeout(timer);playing=false;$('play').textContent='▶ 播放'}
function load(r){
 const url='/gated/frames/'+r.tag+'/'+r.index+'.png';
 if(!cache.has(url)){
  const pic=new Image();pic.src=url;
  cache.set(url,pic.decode().then(()=>{if(pic.width!==1280||pic.height!==256)throw Error('图像尺寸错误');return pic}));
  if(cache.size>16)cache.delete(cache.keys().next().value)
 }
 return cache.get(url)
}
async function show(i){
 const t=++token,r=group[i],pic=load(r);
 for(const e of group.slice(i+1,i+4))load(e).catch(()=>{});
 const ready=await pic;
 if(t!==token)return;
 img=ready;row=r;index=i;details();
 if(playing)timer=setTimeout(()=>show((i+1)%group.length).catch(err),1000/Number($('speed').value))
}
function jump(i){pause();show(Math.min(group.length-1,Math.max(0,i))).catch(err)}
function change(tag,at){
 pause();group=data.rows.filter(r=>r.tag===tag);
 if(!group.length)throw Error('片段不在此次评测范围');
 const i=at==null?0:group.findIndex(r=>r.index===at);
 if(i<0)throw Error('该帧未做配对评测');
 $('clip').value=tag;$('slider').max=group.length-1;
 row=img=null;index=0;reset();
 for(const c of document.querySelectorAll('article canvas')){delete c.dataset.frame;c.getContext('2d').clearRect(0,0,c.width,c.height)}
 for(const id of ['s1','s2','m0','m1','m2','note','coverage','count','sec'])$(id).textContent='';
 $('stamp').textContent='正在加载 '+tag;$('sensors').removeAttribute('href');
 jump(i)
}

function cases(sign){
 const k=$('which').value;
 const eligible=data.rows.flatMap(r=>{
  const pair=k==='f1'?r.metrics.slice(stage,stage+2).map(t=>t.f1):r[mode()].map(g=>g.counts[k]);
  return pair.includes(null)?[]:[{r,d:(pair[1]-pair[0])*sign}]
 }).filter(e=>e.d>0).sort((a,b)=>b.d-a.d);
 if(!eligible.length){$('note').textContent='此项没有符合条件的帧';return}
 const i=eligible.findIndex(v=>v.r===row);
 const next=eligible[(i+1)%eligible.length].r;
 change(next.tag,next.index)
}
async function refresh(){
 const paths=['fixed/live','gated/live','gated/fork','fixed/pilot','gated/pilot'];
 const [old,now,spec,p0,p1,results]=await Promise.all([...paths.map(p=>get('/'+p+'.json')),data?null:get('/gated/comparison.json')]);
 if(spec&&p0&&p1)training([old,now],spec,[p0,p1]);
 if(!audit&&(data||results)){
  const response=await get('/gated/progress.json');
  if(response?.step===(data||results).spec.end&&response?.arm===spec.arm){
   audit=response;
   if(data)tables()
  }
 }
 if(!triad&&spec?.arm==='protected'&&(data||results)){
  const comparison=await get('/gated/full.json');
  if(comparison&&comparison.models.join()===(data||results).models.join()){
   triad=comparison;
   if(data)tables()
  }
 }
 if(!data&&results){
  data=results;
  for(const c of data.clips)$('clip').add(new Option(c.tag+'　24 帧',c.tag));
  tables();summary();switchTab(tab);
  const tag=q('clip','dev-308');
  change(tag,query.has('at')?Number(query.get('at')):tag==='dev-308'?101:null)
 }else if(!data&&old&&now&&spec){
  $('waitText').textContent=old.steps===spec.end&&now.steps>=spec.end?'已到第 '+fmt(spec.end)+' 步，正在提取两组冻结特征、训练解码器并核对同帧指标。':'已更新 '+(Math.min(old.steps,now.steps)-spec.start)+' / '+spec.windows.length+' 批。完成后读取冻结检查点。'
 }
}
for(const i of ['train','stats','replay'])$(i).onclick=()=>switchTab(i);
$('see').onclick=()=>switchTab('train');
$('source').value=q('source','fused')==='direct'?'direct':'fused';
$('source').onchange=()=>{summary();details()};
for(const id of ['lanes','links','overlay']){
 $(id).checked=query.get(id)==='1';$(id).onchange=()=>{if(id==='links'&&$('links').checked)$('lanes').checked=true;paint()}
}
for(const c of document.querySelectorAll('article canvas'))interact(c);
$('bank').onclick=()=>{stage=0;summary();details()};$('head').onclick=()=>{stage=2;summary();details()};
$('clip').onchange=e=>change(e.target.value);$('better').onclick=()=>cases(1);$('worse').onclick=()=>cases(-1);
$('prev').onclick=()=>jump(index-1);$('next').onclick=()=>jump(index+1);$('slider').oninput=e=>jump(Number(e.target.value));
$('play').onclick=()=>{if(playing){pause();return}playing=true;$('play').textContent='Ⅱ 暂停';show(index).catch(err)};
$('copy').onclick=async()=>{
 if(!row)return;pause();
 const p=new URLSearchParams({clip:row.tag,at:row.index,source:mode(),view:stage?'head':'bank'});
 for(const k of ['lanes','links','overlay'])if($(k).checked)p.set(k,'1');
 history.replaceState({},'',location.pathname+'?'+p);
 try{await navigator.clipboard.writeText(location.href);$('copy').textContent='已复制'}catch{$('copy').textContent='已写入地址栏'}
 setTimeout(()=>$('copy').textContent='复制链接',1500)
};
window.onresize=()=>{if(tab==='train'&&lastStates)chart(lastStates)};
document.onkeydown=e=>{
 if(tab!=='replay'||!row||e.target.matches('input,button,select'))return;
 if(e.key==='ArrowRight')jump(index+1);else if(e.key==='ArrowLeft')jump(index-1);
 else if(e.key===' '){e.preventDefault();if(!e.repeat)$('play').click()}
};
switchTab(tab);
async function poll(){try{await refresh()}catch(e){err(e)}finally{setTimeout(poll,data?15000:5000)}}
poll();
