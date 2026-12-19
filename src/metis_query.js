'use strict';
const $=id=>document.getElementById(id),Q=new URLSearchParams(location.search);
const review=window.CameraReview;
const arms=review?.arms||['base','protected','query'],method=review?.method||{base:'原版',protected:'零初始化门控',query:'高分辨率查询',before:'末次修正前',geometry:'仅几何修正',links:'仅连接修正'};
const colors=review?.colors||{base:'#ffbd6b',protected:'#90beff',query:'#48e4cd',before:'#c79efb'};
const cameras={front:'前视',rear:'后视',left:'左视',right:'右视'};
const fmt=n=>Number(n).toLocaleString('en-US'),pct=v=>v==null?'—':(100*v).toFixed(2)+'%',sign=n=>n>0?'+'+n:''+n;
const urlJson=async u=>{const r=await fetch(u);if(!r.ok)throw Error('请求失败 '+u);return r.json()};
let tab=Q.get('tab')||'replay',state,clip,graphs={},at=0,tag,timer,playing=false,ticket=0,changeId=0,loaded='',idx={},timeToken=0;
let mode=Q.get('mode')==='direct'?'direct':'fused',cursor,drag,view={x:0,y:10,z:1};
const footage=new Map(),fields=review?.fields||['reference','lane','join','unknown','miss','samples','van'],footer=document.querySelector('footer');
const style=k=>'style="color:'+colors[k]+'"';
function fault(e){pause();$('live').textContent=e.message;console.error(e)}
function table(headers,rows){
 return '<table><thead><tr>'+headers.map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+
 rows.map(v=>'<tr>'+v.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
}
function box(h,body){return '<div class="box card scroll"><h3>'+h+'</h3>'+body+'</div>'}
function switchTo(t){
 if(review&&t==='vehicles')t='replay';
 tab=['result','training','calibration','vehicles'].includes(t)?t:'replay';pause();
 for(const [a,b] of [['replay','screen'],['training','fit'],['result','eval'],['calibration','optics'],['vehicles','vehiclesPane']]){
  if(review&&a==='vehicles')continue;
  $(a).classList.toggle('sel',a===tab);$(b).hidden=a!==tab||(a==='replay'&&!clip)
 }
 footer.hidden=$('screen').hidden;$('waiting').hidden=tab!=='replay'||!!clip;
 if(state)dashboard()
}
function plot(s){
 const c=$('charts'),w=c.clientWidth,h=210,values=s.curve||[];
 if(!w||!values.length)return;
 c.width=2*w;c.height=2*h;
 const ctx=c.getContext('2d');ctx.scale(2,2);
 const lo=values[0][0],hi=Math.max(lo+1,values.at(-1)[0]),max=Math.max(.1,...values.map(v=>v[1]))*1.05;
 const X=t=>45+(w-82)*(t-lo)/(hi-lo),Y=v=>h-24-(h-40)*v/max;
 ctx.fillStyle='#9fb7ce';ctx.font='12px system-ui';ctx.strokeStyle='#263b4f';
 for(let i=0;i<=4;i++){
  const v=max*i/4,step=Math.round(lo+(hi-lo)*i/4);
  ctx.fillText(v.toFixed(2),2,Y(v)+4);ctx.fillText(fmt(step),X(step)-18,h-3);
  ctx.beginPath();ctx.moveTo(42,Y(v));ctx.lineTo(w-16,Y(v));ctx.stroke()
 }
 ctx.strokeStyle=colors.query;ctx.lineWidth=2;ctx.beginPath();
 for(const [t,v] of values)ctx.lineTo(X(t),Y(v));
 ctx.stroke()
}
function dashboard(){
 if(review)return review.dashboard();
 const paired=state.paired,sta=state.arms,live=sta.query.live,ready=!!paired;
 $('live').textContent='●　查询版 · '+fmt(live.steps)+' 步 · '+(live.device||'').toUpperCase();
 $('title').textContent=tab==='vehicles'?'量产车相机配置与共视范围':tab==='calibration'?'标定诊断 · 固定图像与 LiDAR':tab==='training'?'整模联合训练':'有向连接 · 同帧对照';
 $('badge').textContent='评测权重 '+fmt(state.target)+' 步　·　'+(ready?'9,598 帧已配对':'按完整片段核验中');
 if(tab==='calibration')$('badge').textContent='只读 · 无自动回写';
 if(tab==='vehicles')$('badge').textContent='24 项公开资料 · 按车型版本核对';
 $('download').hidden=!ready||tab==='calibration'||tab==='vehicles';
 $('bench').hidden=tab==='training'||tab==='calibration'||tab==='vehicles';
 $('bench').innerHTML=arms.map(k=>{
  const a=sta[k],m=paired?.summary[k][mode],f=a.count;
  const bar='<div class="qline"><i style="background:'+colors[k]+';width:'+100*f/9598+'%"></i></div>';
  const head='<h3 class="row" '+style(k)+'>'+method[k]+'<small class="right">'+fmt(f)+' / 9,598 帧</small></h3>';
  return '<div class="card">'+head+bar+(m?
    '<div class="metric">'+['车道 F1','半米命中','连接召回'].map((t,j)=>'<div><small>'+t+'</small><b>'+[pct(m.f1),fmt(m.half),pct(m.successor_recall)][j]+'</b></div>').join('')+'</div>':
    '<small>'+(a.complete?'已完成，等待三组配对':a.model?'已完成 '+Object.keys(a.done).length+' / 43 段':a.live.steps<state.target?'训练至 '+fmt(a.live.steps)+' 步':'等待冻结权重')+'</small>')+'</div>'
 }).join('');
 if(tab==='training'){
  $('trio').innerHTML=arms.map(k=>{
   const s=sta[k].live;
   return '<div class="card"><h3 class="row" '+style(k)+'>'+method[k]+'<small class="right">'+(s.device||'').toUpperCase()+'</small></h3><span class="big">'+fmt(s.steps)+'</span> 步　·　第 '+s.epoch+' 轮<p>'+fmt(s.frames)+' / 444,877 帧　·　'+(s.speed||0).toFixed(2)+' 帧/秒</p><small>'+s.clip+'　·　'+new Date(s.updated*1000).toLocaleTimeString()+'</small></div>'
  }).join('');
  $('clock').textContent='查询版从起点累计更新 '+fmt(live.steps-state.start)+' 次。评测任务只读取冻结权重，进度与实时训练分开记录。';
  plot(live)
 }
 if(tab==='result')results();
 if(tab==='calibration')calibration()
}
function results(){
 const p=state.paired;
 if(!p){
  $('reviewTables').innerHTML=box('开发集进度','<p>三份检查点使用同一批完整录制。完成逐帧核对后显示总指标，尚未运行的片段保持空白。</p>');
  $('caseList').innerHTML=table(['片段',...arms.map(k=>method[k])],state.clips.map(c=>[c.tag,...arms.map(k=>state.arms[k].done[c.tag]?'已完成':'—')]));return
 }
 const pack=m=>[pct(m.f1),fmt(m.half)+' / '+fmt(m.target_lanes),fmt(m.true_edges)+' / '+fmt(m.target_edges),pct(m.successor_recall),fmt(m.fp_known),fmt(m.edges-m.true_edges-m.fp_known),fmt(m.repeated)];
 const columns=['模型','车道 F1','半米命中','正确连接','连接召回','已知误接','待核连接','重复车道'];
 let h=['fused','direct','projected'].map((k,i)=>box(['地图融合 · 9,598 帧','当前实测 · 9,598 帧','一秒前历史 · 仅里程计投影'][i],
   table(columns,arms.map(a=>['<b '+style(a)+'>'+method[a]+'</b>',...pack(p.summary[a][k])])))).join('');
 h+=box('末次修正对照 · 相同上游特征和历史',table(columns,['before','geometry','links','fused'].map(k=>[method[k]||'几何与连接同时开启',...pack(p.summary.query[k])]))+
 '<p>只开关最后一次车道解码的修正，保留查询版训练权重和先前历史。已知误接只统计两端已配对且标注明确为负的连接。待核包含未配对车道和关系未知的连接，不应算作正确。</p>');
 const reasons=v=>[v.sourceMissing||0,v.destinationMissing||0,v.bothMissing||0,v.edgeMissing||0];
 h+=box('地图融合 · 从车道匹配到连接命中',table(['模型','参考连接','两端均命中','两端齐备时的连接召回','缺少起点车道','缺少终点车道','缺少两端','有两端却漏连'],arms.map(k=>{
  const m=p.summary[k].fused,[a,b,c,d]=reasons(p.missed[k]),both=m.true_edges+d;
  return [method[k],fmt(m.target_edges),fmt(both),both?pct(m.true_edges/both):'—',...[a,b,c,d].map(fmt)]
 })));
 h+=box('相邻帧 · 车道查询编号',table(['模型','参考车道配对','连续命中','换号','查询编号保持率'],arms.map(k=>{
  const v=p.continuity[k];return [method[k],fmt(v.possible),fmt(v.both),fmt(v.switches),v.both?pct(1-v.switches/v.both):'—']
 }))+'<p>先用里程计对齐相邻帧的参考车道。仅对两帧都命中的车道检查查询编号，不含额外跟踪器。</p>');
 h+=box('正确连接变化的原因 · 按参考车道对逐条追踪',table(['对照','变化','上游未命中','下游未命中','两端未命中','两端均命中但未连'],['base','protected','before'].flatMap(k=>['Gained','Lost'].map(t=>[method[k],t==='Gained'?'查询版新增':'查询版丢失',...reasons(p.causes[k+t])]))));
 if(p.endpoint_distance)h+=box('丢失的正确连接 · 未匹配车道离最近预测多远',table(['相对谁丢失','1 米内未配对','1 至 1.5 米','超过 1.5 米','无发布车道','阈值附近'],['base','protected','before'].map(k=>{
  const d=p.endpoint_distance[k];return [method[k],...['assignment','near','far','noLane','boundary'].map(v=>d[v]||0)]
 }))+'<p>每条丢失连接的上游和下游车道分别计数。按有序中心线的平均点距，寻找最近的已发布车道。回放保存到厘米，阈值两侧各 1 厘米单列。未发布的候选不在这项统计里。</p>');
 h+=box('查询版相对变化 · 按整段有放回抽样 5,000 次',table(['对照','连接召回差值区间','半米命中率差值区间','车道 F1 差值区间'],['base','protected'].map(k=>[method[k],...['connection','half_rate','lane'].map(s=>p.ci[k][s].join(' 至 '))]))+'<p>95% 区间以百分点计，整段抽样保留段内相关性。投影检查只将约一秒前的地图按里程计移到当前帧，不读取遮挡期间的观测。这项检查没有重新运行连续遮挡推理。</p>');
 $('reviewTables').innerHTML=h;
 $('caseList').innerHTML=table(['片段','帧','参考连接','原版正确','门控正确','查询正确','查询半米命中','查询 F1'],p.clips.map(r=>['<button data-tag="'+r.tag+'">'+r.tag+' ↗</button>',r.query.frames,r.query.target_edges,...arms.map(a=>r[a].true_edges),r.query.half,pct(r.query.f1)]));
 document.querySelectorAll('[data-tag]').forEach(b=>b.onclick=()=>{switchTo('replay');change(b.dataset.tag,0).catch(fault)})
}
function current(k){if(review)return review.current(k);return k==='before'?graphs.query?.[at]?.before:graphs[k]?.[at]?.[mode]}
function displayed(k){if(review)return review.displayed(k);return k==='protected'&&$('versus').value==='before'&&mode==='fused'?'before':k}
function draw(arm){
 const c=$('map-'+arm),ctx=c.getContext('2d'),w=c.width,h=c.height,z=24*view.z;
 const k=displayed(arm),g=current(k),ref=clip[at].truth;
 function project(x,y){return [w/2+(y-view.x)*z,h/2-(x-view.y)*z]}
 const xy=p=>project(p[0]/100,p[1]/100);
 function line(pts,color,width,dash=[],arrow=false){
  if(!pts.length)return;
  ctx.strokeStyle=ctx.fillStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);
  ctx.beginPath();for(const [x,y] of pts)ctx.lineTo(x,y);ctx.stroke();
  if(arrow){
   const i=Math.floor(pts.length/2),a=pts[i-1],b=pts[i],ang=Math.atan2(b[1]-a[1],b[0]-a[0]);
   ctx.save();ctx.translate((a[0]+b[0])/2,(a[1]+b[1])/2);ctx.rotate(ang);ctx.beginPath();ctx.moveTo(9,0);ctx.lineTo(-6,6);ctx.lineTo(-6,-6);ctx.closePath();ctx.fill();ctx.restore()
  }
 }
 function dot(p,r,col){ctx.beginPath();ctx.arc(p[0],p[1],r,0,Math.PI*2);ctx.fillStyle=col;ctx.fill()}
 function link(p,a,b,color,wd){
  const start=xy(p[a].at(-1)),end=xy(p[b][0]);
  const len=Math.hypot(start[0]-end[0],start[1]-end[1]);
  line([start,end],color,wd,[9,5],len>15);dot(start,wd+1,color);
  if(len<=15){ctx.setLineDash([]);ctx.beginPath();ctx.arc(end[0],end[1],9,0,Math.PI*2);ctx.stroke()}
 }
 ctx.fillStyle='#091622';ctx.fillRect(0,0,w,h);
 for(let x=-8;x<=28;x+=4)line([project(x,-16),project(x,16)],x?'#1c3246':'#2b475b',2);
 for(let y=-16;y<=16;y+=4)line([project(-8,y),project(28,y)],y?'#1c3246':'#2b475b',2);
 if(review)review.heat(ctx,k,project,z);
 if($('reference').checked)for(const p of ref.p)line(p.map(xy),'#adbdca99',3.4,[10,9]);
 if(g){
  const good=new Set();
  for(const [a,b,v] of g.edges)if(v===1)good.add(g.m[a]+'-'+g.m[b]);
  if($('lane').checked){
   for(const matched of [false,true])g.p.forEach((p,i)=>{
    if((g.m[i]>=0)===matched)line(p.map(xy),colors[k]+(matched?'fa':'70'),matched?4:2.6,[],true)
   })
  }
  if($('miss').checked)for(const [a,b] of ref.edges)if(!good.has(a+'-'+b))link(ref.p,a,b,'#df99ff',3.8);
  if($('join').checked){
   for(const flag of [0,-1,1]){
    if(!flag&&!$('unknown').checked)continue;
    for(const [a,b,v] of g.edges)if(v===flag)link(g.p,a,b,v===1?'#52f4a9':v===-1?'#ff677e':'#a292bb80',v?4:2)
   }
  }
  if(!review&&(k==='query'||k==='before')&&mode==='fused'&&$('samples').checked){
   const raw=graphs.query[at].before;
   raw.p.forEach((p,i)=>p.forEach((a,j)=>{
    const b=p[Math.max(0,j-1)],d=p[Math.min(p.length-1,j+1)],dx=d[0]-b[0],dy=d[1]-b[1],len=Math.max(1,Math.hypot(dx,dy));
    dot(xy(a),3.8,'#ffeca0');
    if(view.z>=1.6){
     for(const off of [-60,-25,25,60])dot(xy([a[0]-dy*off/len,a[1]+dx*off/len]),2,'#ffd87f');
     for(const side of [raw.left,raw.right])dot(xy(side[i][j]),3.3,'#f1acda')
    }
   }))
  }
 }else{
  ctx.fillStyle='#081523b0';ctx.fillRect(0,0,w,h);ctx.textAlign='center';ctx.font='28px system-ui';ctx.fillStyle='#a0b4cc';ctx.fillText('此段尚未完成评测',w/2,h/2);ctx.textAlign='left'
 }
 if(review?.highlight)review.highlight(ctx,project);
 if($('van').checked){ctx.setLineDash([]);MetisVan.draw(ctx,([x,y])=>[...project(x,y),1])}
 if(cursor){
  const [x,y]=cursor;
  line([[x*w,0],[x*w,h]],'#f1f8ff70',1.7);line([[0,y*h],[w,y*h]],'#f1f8ff70',1.7)
 }
 ctx.fillStyle='#96afc8';ctx.font='23px system-ui';ctx.fillText('↑ 前向',17,33);
 ctx.fillText(view.z.toFixed(1)+'×',16,h-16);
 $('h-'+arm).textContent=method[k];$('h-'+arm).style.color=colors[k];
 $('v-'+arm).textContent=g?g.p.length+' 条车道':'待评测';
 $('m-'+arm).innerHTML=g?'<span>半米命中 '+g.counts.half+'</span><span>正确连接 '+g.counts.true_edges+' / '+ref.edges.length+'</span>':'—';
 c.dataset.frame=clip[at].frame
}
function paint(){
 if(!clip)return;
 for(const k of arms)draw(k);
 $('hover').textContent=cursor?'前向 '+(view.y+(.5-cursor[1])*36/view.z).toFixed(2)+' m　右向 '+(view.x+(cursor[0]-.5)*32/view.z).toFixed(2)+' m':'每格 4 米 · 滚轮放大，拖动平移'
}
function reset(){view={x:0,y:10,z:1};cursor=null;drag=null;paint()}
function interact(c){
 function position(e){const r=c.getBoundingClientRect();return [(e.clientX-r.x)/r.width,(e.clientY-r.y)/r.height]}
 function clamp(){
  const dx=16-16/view.z,dy=18-18/view.z;
  view.x=Math.max(-dx,Math.min(dx,view.x));view.y=Math.max(10-dy,Math.min(10+dy,view.y));paint()
 }
 c.onwheel=e=>{
  e.preventDefault();cursor=position(e);const z=Math.min(6,Math.max(1,view.z*Math.exp(-e.deltaY*.0017)));
  view.x+=(cursor[0]-.5)*32*(1/view.z-1/z);view.y+=(.5-cursor[1])*36*(1/view.z-1/z);view.z=z;clamp()
 };
 c.onpointerdown=e=>{drag={...view,point:position(e)};c.setPointerCapture(e.pointerId)};
 c.onpointermove=e=>{
  cursor=position(e);
  if(drag){view.x=drag.x+(drag.point[0]-cursor[0])*32/view.z;view.y=drag.y+(cursor[1]-drag.point[1])*36/view.z}
  clamp()
 };
 c.onpointerleave=()=>{cursor=null;paint()};c.onlostpointercapture=()=>{drag=null};c.ondblclick=reset
}
function describe(){
 if(!clip)return;
 const r=clip[at],k=$('versus').value,m=$('by').value,old=current(k),now=current(review?.focus||'query');
 $('raw').href=$('original').href='http://127.0.0.1:32785/?clip='+tag+'&at='+at+'&layers=cloud&scene=top&points=both';
 $('stamp').textContent=tag+'　·　帧 '+r.frame+'　·　'+r.time.toFixed(3)+' s';
 $('counts').innerHTML='<span>参考车道 '+r.truth.p.length+'</span><span>参考连接 '+r.truth.edges.length+'</span>';
 $('sec').textContent=(r.time-clip[0].time).toFixed(2)+' s';$('slider').value=at;$('count').textContent=(at+1)+' / '+clip.length;
 $('sub').textContent=$('by').selectedOptions[0].textContent+' · '+method[k]+' → '+(review?method[review.focus]:'查询版');
 $('frameDelta').innerHTML=old&&now?'<span '+style(k)+'>'+old.counts[m]+'</span> → <span class="new">'+now.counts[m]+'</span>':'评测进行中';
 $('detail').textContent=old&&now?'半米命中 '+sign(now.counts.half-old.counts.half)+'　·　正确连接 '+sign(now.counts.true_edges-old.counts.true_edges):'已完成的模型结果会先显示。';
 const missed=now?.counts;
 $('note').textContent=missed?(review?method[review.focus]:'查询版')+'　命中车道 '+missed.tp+' / '+missed.target_lanes+'　·　发布连接 '+missed.edges+'　·　正确 '+missed.true_edges+'　·　已知误接 '+missed.fp_known+'　·　待核 '+(missed.edges-missed.true_edges-missed.fp_known)+'　·　漏接 '+(missed.target_edges-missed.true_edges):'片段沿时间顺序推理。尚未完成的模型不会用其他版本结果填充。';
 if(review)review.perFrame();
 paint()
}
function picture(t,i){
 const key=t+'-'+i;
 if(!footage.has(key)){
  const p=Promise.all(Object.keys(cameras).map(async k=>{
   const image=new Image();image.src='/camera/'+t+'/'+i+'/'+k+'.jpg';await image.decode();return image
  }));
  footage.set(key,p);
  if(footage.size>15)footage.delete(footage.keys().next().value)
 }
 return footage.get(key)
}
function pause(){playing=false;clearTimeout(timer);$('play').textContent='▶ 播放'}
async function show(i){
 if(!clip)return;
 const token=++ticket,p=picture(tag,i);
 for(let j=i+1;j<Math.min(clip.length,i+5);j++)picture(tag,j).catch(()=>{});
 const images=await p;
 if(ticket!==token)return;
 at=i;
 Object.keys(cameras).forEach((k,j)=>{
  const c=$('cam-'+k);c.getContext('2d').drawImage(images[j],0,0,480,270);c.dataset.frame=clip[at].frame
 });
 describe();
 if(playing)timer=setTimeout(()=>show((at+1)%clip.length).catch(fault),1000/Number($('speed').value))
}
function jump(i){pause();if(clip)show(Math.min(clip.length-1,Math.max(i,0))).catch(fault)}
function available(t){return arms.filter(k=>state.arms[k].done[t])}
function version(t){return available(t).join(',')+(review&&state.control[t]?'+control':'')}
async function change(t,i=0){
 pause();ticket++;const id=++changeId;
 const keys=available(t);
 if(!keys.includes('base'))return;
 const stamp=version(t);
 const [payloads,control]=await Promise.all([Promise.all(keys.map(k=>urlJson('/data/'+k+'/'+t+'.json'))),
   review&&state.control[t]?urlJson('/data/control/'+t+'.json'):null]);
 if(id!==changeId)return;
 const ref=payloads[0],staged={};
 payloads.forEach((v,j)=>{
  if(v.model!==state.arms[keys[j]].model||v.step!==state.target||v.tag!==t||v.sha!==ref.sha||
     v.rows.length!==ref.rows.length||v.rows.some((r,n)=>r.index!==n||r.frame!==ref.rows[n].frame||r.time!==ref.rows[n].time))throw Error('片段帧号或模型版本不一致');
  staged[keys[j]]=v.rows
 });
 if(control){
  if(control.length!==ref.rows.length||control.some((v,n)=>v.frame!==ref.rows[n].frame))throw Error('标定帧号不一致');
  staged.control=control
 }
 if(i<0||i>=ref.rows.length||!Number.isInteger(i))throw Error('无此帧');
 await picture(t,i);if(id!==changeId)return;
 graphs=staged;clip=ref.rows;loaded=stamp;tag=t;$('clip').value=t;$('slider').max=clip.length-1;
 at=i;view={x:0,y:10,z:1};cursor=null;drag=null;
 switchTo(tab);await show(i)
}
function setMode(s){
 mode=s==='direct'?'direct':'fused';$('fused').classList.toggle('sel',mode==='fused');$('direct').classList.toggle('sel',mode==='direct');
 if(review)review.mode();else{
 $('samples').disabled=mode==='direct';$('versus').options[2].disabled=mode==='direct';
 if(mode==='direct'&&$('versus').value==='before')$('versus').value='base';
 }
 $('more').disabled=$('less').disabled=mode==='direct'||!state?.paired;
 if(state)dashboard();describe()
}
function example(up){
 if(review?.example&&review.example(up))return;
 const key=$('versus').value+'_'+$('by').value+'_'+(up?'up':'down'),cases=state.paired.cases[key]||[];
 if(!cases.length){$('note').textContent='没有符合条件的帧';return}
 const n=idx[key]||0;idx[key]=(n+1)%cases.length;change(cases[n][1],cases[n][2]).catch(fault)
}
function setSelect(k,val){if(Array.from($(k).options).some(o=>o.value===val))$(k).value=val}
function prepare(){
 if(review)review.prepare();else $('showFamily').onchange=e=>{
  let total=0;
  for(const r of document.querySelectorAll('#models tbody tr')){
   r.hidden=!!e.target.value&&r.dataset.kind!==e.target.value;
   if(!r.hidden)total++
  }
  $('entries').textContent=total+' 项';document.querySelector('#models .scroll').scrollTop=0
 };
 for(const [k,v] of Object.entries(cameras)){
  const box=document.createElement('div');box.className='picture';
  box.innerHTML='<canvas id="cam-'+k+'" width="480" height="270" aria-label="'+v+'"></canvas><small>'+v+'</small>';
  document.querySelector('.poster').append(box)
 }
 for(const k of arms){
  const box=document.createElement('article');box.className='card';
  box.innerHTML='<h3 class="row" '+style(k)+'><span id="h-'+k+'"></span><small id="v-'+k+'" class="right"></small></h3><div class="plot"><canvas id="map-'+k+'" width="768" height="864" aria-label="'+method[k]+'"></canvas></div><div class="meta" id="m-'+k+'"></div>';
  $('canvasGrid').append(box);interact($('map-'+k))
 }
 setSelect('versus',Q.get('vs'));setSelect('by',Q.get('by'));
 for(const key of fields){if(Q.has(key))$(key).checked=Q.get(key)==='1';$(key).onchange=paint}
 for(const t of ['replay','training','result','calibration'])$(t).onclick=()=>switchTo(t);
 for(const m of ['fused','direct'])$(m).onclick=()=>setMode(m);
 $('more').onclick=()=>example(true);$('less').onclick=()=>example(false);
 $('clip').onchange=e=>change(e.target.value).catch(fault);
 $('versus').onchange=$('by').onchange=()=>{if(review?.sync)review.sync();describe()};
 $('back').onclick=()=>jump(at-1);$('next').onclick=()=>jump(at+1);
 $('play').onclick=()=>{if(playing){pause();return}playing=true;$('play').textContent='Ⅱ 暂停';show(at).catch(fault)};
 $('slider').oninput=e=>jump(+e.target.value);$('reset').onclick=reset;
 $('copy').onclick=async()=>{
  pause();const params=new URLSearchParams({clip:tag,at,mode,vs:$('versus').value,by:$('by').value});
  for(const k of fields)params.set(k,$(k).checked?'1':'0');
  if(review)review.copy(params);
  history.replaceState(null,'','?'+params);
  try{await navigator.clipboard.writeText(location.href);$('copy').textContent='已复制'}catch{$('copy').textContent='链接已写入地址栏'}
  setTimeout(()=>$('copy').textContent='复制链接',1500)
 };
 window.onresize=()=>{if(state&&tab==='training')plot(state.arms[review?.focus||'query'].live)};
 document.onkeydown=e=>{
  if(!clip||tab!=='replay'||e.target.matches('select,button,input'))return;
  if(e.key==='ArrowRight')jump(at+1);else if(e.key==='ArrowLeft')jump(at-1);
  else if(e.key===' '){e.preventDefault();if(!e.repeat)$('play').click()}
 };
 switchTo(tab);setMode(mode)
}
async function refresh(){
 try{
  state=await urlJson('/status.json');
  const done=state.arms.base.done,options=state.clips.filter(v=>done[v.tag]);
  if(options.length!==$('clip').options.length){
   $('clip').replaceChildren();
   for(const v of options)$('clip').add(new Option(v.tag+' · '+v.n+' 帧',v.tag));
   if(tag)$('clip').value=tag
  }
  $('more').disabled=$('less').disabled=mode==='direct'||!state.paired;
  dashboard();
  if(!clip&&options.length){
   const t=Q.get('clip')||review?.initial()||(done['dev-308']?'dev-308':options[0].tag);
   if(done[t])await change(t,Q.has('at')?Number(Q.get('at')):t==='dev-308'?102:0);
   else $('waiting').textContent=t+' 片段正在评测，完成后自动读取。'
  }else if(clip&&loaded!==version(tag)&&!playing)await change(tag,at)
 }catch(e){fault(e)}
 finally{setTimeout(refresh,state?.paired?20000:9000)}
}
prepare();refresh()

let support;
function coverage(){
 const group=support[+$('angle').value],pixels=atob(group.pixels);
 const c=$('coverage'),ctx=c.getContext('2d'),colors={0:'#081423',1:'#156563',2:'#285e93',4:'#604597',8:'#195070'};
 ctx.fillStyle=colors[0];ctx.fillRect(0,0,768,864);
 const dx=768/256,dy=864/256;
 for(let i=0;i<256;i++){
  for(let j=0;j<256;){
   const v=pixels.charCodeAt(i*256+j);let k=j+1;
   while(k<256&&pixels.charCodeAt(i*256+k)===v)k++;
   ctx.fillStyle=colors[v]||'#ffcb67';ctx.fillRect(j*dx,Math.floor((255-i)*dy),(k-j)*dx,Math.ceil(dy)+1);
   j=k
  }
 }
 ctx.strokeStyle='#ecf7ff55';ctx.lineWidth=2;ctx.setLineDash([9,8]);ctx.font='22px system-ui';ctx.fillStyle='#dbeffa';
 for(const r of [8,16]){ctx.beginPath();ctx.arc(384,672,r*24,0,2*Math.PI);ctx.stroke();ctx.fillText(r+' m',399,662-r*24)}
 ctx.setLineDash([]);ctx.font='bold 28px system-ui';ctx.textAlign='center';
 for(const [t,x,y] of [['前视',384,75],['左视',92,677],['右视',676,677],['后视',384,843]])ctx.fillText(t,x,y);
 MetisVan.draw(ctx,([x,y])=>[384+24*y,672-24*x,1]);
 const v=group.stats[0].share;
 $('distribution').innerHTML='<div class="row"><span class="old">多路重叠　<b>'+pct(v[2])+'</b></span><span class="new">单路　'+pct(v[1])+'</span><span class="muted">未覆盖　'+pct(v[0])+'</span></div>'+
   [2,1,0].map(i=>'<i style="width:'+v[i]*100+'%;background:'+['#364c60','#39c9b0','#ffcb67'][i]+'"></i>').join('');
 $('radii').innerHTML=table(['距离','多路重叠','单路覆盖','未覆盖'],group.stats.map((s,i)=>[['整个核心区','8 m 以内','8 到 16 m','16 m 及以上'][i],...s.share.slice().reverse().map(pct)]))
}
function calibration(){
 if(!support){
  urlJson('/coverage.json').then(v=>{support=v;coverage();$('angle').onchange=coverage}).catch(fault)
 }
 const p=state.diagnostics||state.paired||{};
 let h='';
 const units={nominal:'无扰动',yaw:'偏航 ±1°',mount:'偏航、俯仰、高度与视场'};
 const pair=(v,k)=>v.before[k].toFixed(3)+' → '+v.after[k].toFixed(3);
 if(Object.keys(p.estimates||{}).length){
  const latest=p.estimates.query||p.estimates.start;
  const rows=Object.values(p.estimates).flatMap(v=>Object.entries(v.results).map(([k,r])=>
   [fmt(v.step),units[k],...['yaw_deg','pitch_deg','roll_deg','position_cm','fov_deg'].map(col=>pair(r,col)),fmt(r.improved_yaw)+' / '+fmt(r.n)]));
  h+=box('相机标定 · 粗标定与内部候选的平均绝对误差',table(['步数','输入扰动','偏航 °','俯仰 °','横滚 °','位置 cm','水平视场 °','偏航改善次数'],rows)+
   '<p>8 段共 192 帧，每帧 4 路。表中为输入粗标定误差 → 内部候选误差，越小越好。用录制车架参数作参考，保持原始图像不变。当前内部候选会令正确的标定偏离参考值，请勿作为实车标定使用。</p>');
  h+=box('第 25,838 帧 · 偏航候选 · '+fmt(latest.step)+' 步',table(['相机','参考 °','输入 °','建议 °','提示权重'],latest.examples.map(e=>[cameras[e.camera],...e.yaw.map(x=>x.toFixed(3)),e.hint_weight.toFixed(3)]))+
   '<p>权重只控制位置提示的强弱，尚未校准为标定可信度。未在不同实车上验证。</p>')
 }
 for(const s of Object.values(p.sensitivity||{})){
  const desc={nominal:'无扰动',no_hint:'关闭注意力标定提示',hint_yaw:'仅提示偏航 ±1°',grid_yaw:'仅投影偏航 ±1°',both_yaw:'两路偏航 ±1°',mount_error:'两路综合偏差'};
  h+=box('标定敏感性 · 第 '+fmt(s.step)+' 步 · 192 帧',table(['条件','实测偏移均值 cm','融合偏移均值 cm','融合偏移 P90 cm','半米命中','正确连接'],Object.entries(s.results).map(([k,v])=>[desc[k],v.direct.mean_cm.toFixed(2),v.fused.mean_cm.toFixed(2),v.fused.p90_cm.toFixed(2),v.fused.half,v.fused.true_edges]))+
   '<p>跟踪无扰动时发布的同一批查询，比较中心线位置变化。综合偏差含相机高度 +15 cm、偏航及俯仰各 ±1° 和视场 ±3°。这里只改变输入参数，不代表换车验证。</p>')
 }

 $('calTables').innerHTML=h||'<p>等候冻结权重核验</p>';
}
