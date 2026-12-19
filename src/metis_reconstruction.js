/* All panes come from one immutable PNG strip and share one clock, mask and viewport. */
'use strict';
const $=s=>document.getElementById(s),args=new URLSearchParams(location.search);
const meta={
 reference:['同帧参考图','四路投影','#d8e6f6','四路相机与同帧 LiDAR 高度估计'],
 native:['压缩前','256 × 256','#60e3ca','原生分支 16 通道，压缩卷积之前'],
 compressed:['压缩后','64 × 64','#ffbf72','步长为 4 的卷积输出，12 通道，尚未加到主特征'],
 single:['单帧融合','32² + 64²','#98c7ff','加入原生残差和外围上下文，当前时刻复制成双帧'],
 temporal:['时序融合','32² + 64²','#c7adff','里程对齐与历史匹配之后，加入地图先验之前'],
 map:['地图融合','32² + 64²','#e8a6ca','当前观测、历史支持及原 OSM 先验融合后'],
 mixed:['相加后细节','64 × 64','#f2a689','只读取原生残差加到相机细节后的 12 通道'],
 separate:['分通道对照','32² + 64²','#72eb98','诊断专用。保留 48 通道单帧主干，另取 12 通道主细节和 12 通道压缩原生特征，不使用重复帧'],
 spatial:['初次融合','32 × 32','#72d9ff','DINOv3 相机特征与 LiDAR 融合，仅读取 24 通道主特征'],
 spatialDetail:['初融 + 细节','32² + 64²','#8ed497','初融主特征与同步输出的 12 通道细节，尚未加入原生分支']
};
const tabs={four:['native','compressed','temporal'],dino:['spatial','spatialDetail','single'],
 fusion:['single','temporal','map'],mix:['mixed','single','separate']};
const order=['native','compressed','spatial','spatialDetail','mixed','single','temporal','map','separate'];
let data,rec,frame,row,at=0,ticket=0,timer,running=false;
let mode=Object.hasOwn(tabs,args.get('view'))?args.get('view'):'four',error=args.get('show')==='error';
let view={x:128,y:128,z:1},cursor,drag;
const cache=new Map(),cards=new Map();
const index=k=>data.keys.indexOf(k);
const pct=v=>v==null?'—':v.toFixed(1)+'%';
const fixed=(n,digits=1)=>n==null?'—':n.toFixed(digits);
function halt(){
 running=false;clearTimeout(timer);$('play').textContent='▶ 播放'
}
function fail(e){halt();$('stamp').textContent=e.message;console.error(e)}
function tilePath(r,n){return '/api/reconstruction/'+r.tag+'/'+r.rows[n].index+'.png'}
function load(r,n){
 const key=tilePath(r,n);
 if(!cache.has(key)){
  const img=new Image();img.src=key;
  cache.set(key,img.decode().then(()=>{
   if(img.width!==256*(data.keys.length+1)||img.height!==256)throw Error('重建帧的通道数不符');
   return img
  }));
  if(cache.size>12)cache.delete(cache.keys().next().value)
 }
 return cache.get(key)
}
function summary(){
 $('net').textContent='冻结 · 更新 '+data.step.toLocaleString()+'　|　9 个独立解码器';
 const a=data.audit;
 $('summary').textContent=a?data.dev+' 帧 · '+a.marked+' 帧有参考边缘 · 平均可见 '+fixed(a.visiblePct)+'%':data.dev+' 帧 · 仅统计可见区域';
 if(a){
  $('sweep').textContent='标线邻域灰度梯度的默认阈值为 12。按压缩后、相加后细节、单帧融合、分通道对照的顺序，'+
   Object.entries(a.edgeF1).map(([t,s])=>'阈值 '+t+' 时为 '+['compressed','mixed','single','separate'].map(k=>pct(s[k])).join(' / ')).join('，')+
   '。原生细节乘 0.1 后，均方根幅值为另一支细节的 '+fixed(a.residualPct,2)+'%。'
 }
 $('bars').innerHTML='<div class="bar muted"><b>特征</b><span></span><span>边缘 F1</span><span>梯度相关</span><span>RGB 误差</span></div>'+
  order.map(k=>{
   const m=data.summary[index(k)],v=meta[k],log=data.logs[index(k)];
   return '<div class="bar" title="'+v[3]+' · '+log.params.toLocaleString()+' 个参数"><b style="color:'+v[2]+'">'+v[0]+'</b><div class="track"><i style="width:'+m.f1+'%;background:'+v[2]+'"></i></div><span>'+pct(m.f1)+'</span><span>'+fixed(m.corr,3)+'</span><span>'+fixed(m.mae)+'</span></div>'
  }).join('')
}
function reset(){view={x:128,y:128,z:1};cursor=null;paint()}
function clamp(){
 const d=128/view.z;view.x=Math.min(256-d,Math.max(d,view.x));view.y=Math.min(256-d,Math.max(d,view.y))
}
function pos(c,e){
 const b=c.getBoundingClientRect();return [(e.clientX-b.x)/b.width,(e.clientY-b.y)/b.height]
}
function interact(c){
 c.onwheel=e=>{
  e.preventDefault();const [u,v]=pos(c,e),z=Math.min(7,Math.max(1,view.z*Math.exp(-.0016*e.deltaY)));
  view.x+=(u-.5)*256*(1/view.z-1/z);view.y+=(v-.5)*256*(1/view.z-1/z);
  view.z=z;clamp();cursor=[u,v];paint()
 };
 c.onpointerdown=e=>{drag={p:pos(c,e),x:view.x,y:view.y};c.setPointerCapture(e.pointerId)};
 c.onpointermove=e=>{
  cursor=pos(c,e);
  if(drag){
   view.x=drag.x+(drag.p[0]-cursor[0])*256/view.z;view.y=drag.y+(drag.p[1]-cursor[1])*256/view.z;clamp()
  }
  paint()
 };
 c.onpointerleave=()=>{cursor=null;paint()};
 c.onlostpointercapture=()=>{drag=null};c.ondblclick=reset
}
function tiles(){
 cards.clear();$('tiles').replaceChildren();
 for(const t of Object.keys(tabs))$(t).classList.toggle('active',mode===t);
 for(const id of ['rgb','error'])$(id).classList.toggle('active',error===(id==='error'));
 for(const key of ['reference',...tabs[mode]]){
  const [name,size,col,tip]=meta[key],box=document.createElement('article');
  box.style.setProperty('--accent',col);box.title=tip;box.dataset.key=key;
  box.innerHTML='<h3>'+name+'<small>'+size+'</small></h3><canvas width="512" height="576" aria-label="'+name+'"></canvas><div class="info"></div>';
  $('tiles').append(box);const c=box.querySelector('canvas');
  interact(c);cards.set(key,{c,info:box.querySelector('.info')})
 }
 if(row)details();paint()
}
const diff=document.createElement('canvas');
function heatmap(){
 diff.width=frame.width;diff.height=256;
 const ctx=diff.getContext('2d',{willReadFrequently:true});
 ctx.drawImage(frame,0,0);
 const img=ctx.getImageData(0,0,diff.width,256),v=img.data;
 for(let y=0;y<256;y++)for(let x=256;x<diff.width;x++){
  const i=(y*diff.width+x)*4,j=(y*diff.width+x%256)*4;
  if(!v[i+3])continue;
  const d=(Math.abs(v[i]-v[j])+Math.abs(v[i+1]-v[j+1])+Math.abs(v[i+2]-v[j+2]))/3;
  v[i]=Math.min(255,10+d*4);v[i+1]=27+Math.min(165,d*1.65);v[i+2]=Math.max(40,95-d)
 }
 ctx.putImageData(img,0,0)
}
function paint(){
 if(!frame)return;
 const size=256/view.z;
 for(const [k,{c}] of cards){
  const ctx=c.getContext('2d'),w=c.width,h=c.height;
  ctx.clearRect(0,0,w,h);ctx.imageSmoothingEnabled=view.z<1.75;
  ctx.drawImage(error?diff:frame,(1+index(k))*256+view.x-size/2,view.y-size/2,size,size,0,0,w,h);
  c.dataset.frame=row.frame;
  if(cursor){
   const x=cursor[0]*w,y=cursor[1]*h;
   ctx.lineWidth=1.6;ctx.strokeStyle='#f5fffbdb';ctx.beginPath();
   ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.moveTo(0,y);ctx.lineTo(w,y);ctx.stroke();
   ctx.beginPath();ctx.arc(x,y,6,0,Math.PI*2);ctx.stroke()
  }
 }
 $('coords').textContent=cursor?'前向 '+(28-(view.y+(cursor[1]-.5)*size)*36/256).toFixed(2)+' m　右向 '+((view.x+(cursor[0]-.5)*size)*32/256-16).toFixed(2)+' m':
  (error?'深蓝 → 橙黄 · RGB 误差递增':'同步视野')+'　'+view.z.toFixed(1)+'×'
}
function details(){
 $('index').textContent=(at+1)+' / '+rec.count;
 $('offset').textContent=(row.time-rec.rows[0].time).toFixed(2)+' s';
 $('frame').value=at;
 $('stamp').textContent='帧 '+row.frame+'　·　'+row.time.toFixed(3)+' s　·　'+(rec.split==='dev'?'开发集':'训练来源演示');
 $('raw').href='/?clip='+rec.tag+'&at='+row.index+'&scene=top&layers=cloud';
 $('strip').href=tilePath(rec,at);
 for(const [k,{info}] of cards){
  const m=row.metrics[index(k)];
  info.innerHTML=m?'<span>边缘 F1　<b>'+pct(m.f1)+'</b></span><span>误差　<b>'+fixed(m.mae)+'</b></span>':
   '<span>有效面积　<b>'+row.coverage.toFixed(1)+'%</b></span><span>256 × 256</span>'
 }
 const named=k=>row.metrics[index(k)],dev=rec.split==='dev';
 const value=(a,b,field)=>{
  const u=named(a)[field],v=named(b)[field];
  return u==null||v==null?'—':fixed(u,field==='corr'?3:1)+' → '+fixed(v,field==='corr'?3:1)
 };
 const messages={
  four:'压缩前后，标线附近的边缘 F1 为 <b>'+value('native','compressed','f1')+'</b>%。时序融合还包含相机主干与其他细节，不能把与压缩后的全部差异都归因于时序。',
  dino:'初次融合主特征与加入同步细节后的 RGB 误差为 <b>'+value('spatial','spatialDetail','mae')+'</b>。前两张重建不含原生分支、历史或 SD 先验。',
  fusion:'单帧到时序的标线梯度相关为 <b>'+value('single','temporal','corr')+'</b>，再加入地图信息后为 <b>'+fixed(named('map').corr,3)+'</b>。对齐时只使用过去帧。',
  mix:'现有单帧融合与等宽分通道对照的边缘 F1 为 <b>'+value('single','separate','f1')+'</b>%。两者均为 72 通道输入。分通道保留独立的原生投影，取代对齐后的重复帧细节。'
 };
 $('caseHead').textContent=dev?'同帧对照 · '+rec.tag:'额外演示 · '+rec.tag;
 $('explain').innerHTML=!dev?'本段来自整模训练清单，未用于拟合解码器。仅报告可见区域 RGB 误差，不计入开发集统计。':
  named('native').f1==null?'本帧标线邻域内没有达到阈值的参考边缘，边缘 F1 留空。':messages[mode];
 $('sample').textContent='40 段 '+data.train+' 帧训练解码器 · 8 段 '+data.dev+' 帧开发集 · 每个解码器 28 轮。'
}
async function show(n){
 const id=++ticket,r=rec;
 const i=Math.max(0,Math.min(r.count-1,n));
 const ready=load(r,i);
 for(let j=i+1;j<Math.min(r.count,i+4);j++)load(r,j).catch(()=>{});
 const img=await ready;
 if(id!==ticket)return;
 at=i;row=r.rows[i];frame=img;
 if(error)heatmap();
 details();paint();
 if(running)timer=setTimeout(()=>show((i+1)%rec.count).catch(fail),1000/Number($('speed').value))
}
function jump(i){halt();show(i).catch(fail)}
function change(tag,offset){
 halt();rec=data.records.find(r=>r.tag===tag);
 if(!rec)throw Error('该冻结版本中没有此段重建');
 $('list').value=tag;$('frame').max=rec.count-1;
 at=0;row=null;frame=null;reset();
 $('stamp').textContent='读取 '+tag+' …';
 $('raw').removeAttribute('href');$('strip').removeAttribute('href');
 for(const k of ['index','offset','caseHead','explain','coords'])$(k).textContent='';
 for(const {c,info} of cards.values()){
  c.getContext('2d').clearRect(0,0,c.width,c.height);
  delete c.dataset.frame;info.textContent='';
 }
 jump(offset)
}
function best(kind){
 const pairs=data.records.filter(r=>r.split==='dev').flatMap(r=>r.rows.map((v,i)=>{
  const m=k=>v.metrics[index(k)];
  const d=kind==='worst'?m('native').f1-m('compressed').f1:
   (m('temporal').corr-m('single').corr)*(kind==='drop'?-1:1);
  return {r,i,d,n:m('native').reference}
 })).filter(v=>v.n>=80);
 const v=pairs.sort((a,b)=>b.d-a.d)[0];
 mode=kind==='worst'?'four':'fusion';tiles();change(v.r.tag,v.i)
}
function play(){
 if(running){halt();return}
 running=true;$('play').textContent='Ⅱ 暂停';show(at).catch(fail)
}
function link(){
 const q=new URLSearchParams({clip:rec.tag,at:row.index,view:mode,show:error?'error':'rgb',step:data.step});
 q.set('zoom',[view.x,view.y,view.z].map(v=>v.toFixed(3)).join(','));
 return location.origin+location.pathname+'?'+q
}
async function init(){
 const [res,info]=await Promise.all([fetch('/api/reconstruction'),fetch('/api/clips').then(r=>r.json())]);
 if(!res.ok)throw Error('冻结重建数据尚未发布');
 data=await res.json();
 if(args.has('step')&&+args.get('step')!==data.step)throw Error('冻结检查点版本不一致');
 if(data.keys.length!==order.length||order.some(v=>index(v)<0))throw Error('特征版本不符');
 $('train').href=info.viewer;
 for(const r of data.records){
  if(r.step!==data.step||r.rows.length!==r.count||r.rows.some((x,j)=>x.index!==r.start+j||x.metrics.length!==data.keys.length))throw Error('重建序列不匹配');
  $('list').add(new Option((r.split==='dev'?'开发':'演示')+' · '+r.tag+'　'+r.count+' 帧',r.tag))
 }
 $('list').onchange=()=>change($('list').value,0);
 $('reset').onclick=reset;
 $('frame').oninput=e=>jump(+e.target.value);
 $('play').onclick=play;
 $('prev').onclick=()=>jump(at-1);$('next').onclick=()=>jump(at+1);
 for(const t of Object.keys(tabs))$(t).onclick=()=>{mode=t;tiles()};
 for(const id of ['rgb','error'])$(id).onclick=()=>{error=id==='error';if(frame&&error)heatmap();tiles()};
 for(const id of ['worst','gain','drop'])$(id).onclick=()=>best(id);
 $('copy').onclick=async()=>{
  if(!row)return;halt();history.replaceState(null,'',link());
  try{await navigator.clipboard.writeText(location.href);$('copy').textContent='已复制'}
  catch{$('copy').textContent='链接已写入地址栏'}
  setTimeout(()=>$('copy').textContent='复制链接',1800)
 };
 document.onkeydown=e=>{
  if(e.target.matches('input,select,button'))return;
  if(e.key==='ArrowRight')jump(at+1);else if(e.key==='ArrowLeft')jump(at-1);
  else if(e.key===' '){e.preventDefault();if(!e.repeat)play()}
 };
 summary();tiles();
 const tag=args.get('clip')||'dev-308',r=data.records.find(t=>t.tag===tag);
 let offset=args.has('at')?r?.rows.findIndex(t=>t.index===Number(args.get('at'))):tag==='dev-308'?7:0;
 if(offset<0)throw Error('此帧不在冻结版本的审阅范围内');
 change(tag,offset);
 const z=(args.get('zoom')||'').split(',').map(Number);
 if(z.length===3&&z.every(Number.isFinite)&&z[2]>=1&&z[2]<=7){view={x:z[0],y:z[1],z:z[2]};clamp()}
}
init().catch(fail);
