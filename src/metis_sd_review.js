/* Read-only Town15 SD review. The model and the OSM prior have no dependency on this code. */
'use strict';
const SDReview=(()=>{
 const el=id=>document.getElementById(id);
 const keys={
  sdAxis:['方向线','#6ea9ff','按方向分组的车行道轴线，箭头表示通行方向'],
  sdCount:['车道数','#72e6ff','同方向 driving 车道数，包含渐变段'],
  sdSpeed:['限速','#ffbc75','按车道和位置读取 speed，保留原始 mph'],
  sdLights:['灯位','#ffe68e','静态灯杆锚点，标记不代表实时灯色'],
  sdTurns:['转向限制','#c3a0ff','行车道有向连接及其他车道才有的出口，缺边不能判定禁转'],
  sdSigns:['牌面与地标','#ff94be','标志和地面限速物体的原始名称，单位未知']
 };
 const paint=Object.keys(keys);
 const turns={Left:'左转',Right:'右转',Straight:'直行',UTurn:'掉头'};
 const special={stop:'停车',yield:'让行',traffic_light:'灯位'};
 const dist=([x,y])=>Math.hypot(x,y),by=(a,b)=>a.cost-b.cost;
 let db,sections,focus,local,drawn,initError;
 function available(){return !!db}
 async function init(){
  try{
   const response=await fetch('/maps/Town15-sd-review.json',{cache:'no-store'});
   if(!response.ok)throw Error('SD 审阅地图未生成');
   const parsed=await response.json();
   if(parsed.schema!=='Optimus.SD.review/1'||parsed.counts.groups!==parsed.groups.length)throw Error('SD 地图版本错误');
   sections=parsed.groups;
   for(const g of sections){
    const x=g.p.map(v=>v[0]),y=g.p.map(v=>v[1]);
    g.bounds=[Math.min(...x),Math.min(...y),Math.max(...x),Math.max(...y)];
    g.moves=[];g.gaps=[]
   }
   for(const t of parsed.turns)sections[t.src].moves.push(t);
   for(const t of parsed.restrictions.unlinked)sections[t.src].gaps.push(t);
   db=parsed;initAtlas()
  }catch(e){
   initError=e.message;el('sdAtlasOpen').disabled=true;
   el('reviewLink').textContent='SD 审阅不可用';el('reviewLink').title=e.message
  }
 }
 function values(g,k){
  const s=g.reverse?g.s1-k*(g.s1-g.s0)/(g.p.length-1):g.s0+k*(g.s1-g.s0)/(g.p.length-1);
  const lanes=g.lanes.map(lid=>g.speeds[lid].filter(v=>v.s<=s+1e-8).at(-1));
  return [...new Map(lanes.map(v=>[v.value,v])).values()]
 }
 function textSpeed(g,k,short=false){
  const a=values(g,k);
  return a.map(v=>v.value).join('/')+' mph'+(short?'':' · '+a.map(v=>v.kph.toFixed(1)).join('/')+' km/h')
 }
 function laneRows(g){
  return g.lanes.map((lid,i)=>{
   const moves=g.moves.filter(t=>t.lane===lid);
   const gaps=g.gaps.filter(t=>t.lane===lid);
   const names=moves.map(t=>'<span title="路口 '+t.junction+' · 连接 '+t.connection+' · '+(t.evidence==='angle'?'由角度分类':'来自 turnRelation')+'">'+turns[t.turn]+' → R'+sections[t.dst].road+'</span>');
   return '<div class="sdLane"><b>车道 '+lid+'</b>'+(names.join('　')||'<small>未列路口连接</small>')+
    (gaps.length?'<em>未连 '+gaps.map(t=>turns[t.turn]+' R'+sections[t.dst].road).join('、')+'</em>':'')+'</div>'
  }).join('')
 }
 function prepare(row,opt,pin,all){
  const show=paint.some(k=>opt[k])&&!!db;
  el('sdPanel').hidden=!show;
  el('tele').hidden=show;el('trace').parentElement.hidden=show;
  if(!show||!row.sdPose){
   local=null;
   if(show)el('sdInfo').textContent='缺少可用定位，当前帧无地图叠加';
   return
  }
  const [x,y,a]=row.sdPose,c=Math.cos(a),s=Math.sin(a);
  function point([u,v]){return [(u-x)*c+(v-y)*s,(v-y)*c-(u-x)*s]}
  const inside=([u,v])=>all?u>=-32&&u<=55&&Math.abs(v)<=32:u>=-8&&u<=28&&Math.abs(v)<=16;
  const paths=[],byId=new Map(),pins=[];
  for(const g of sections){
   const [u,v,w,h]=g.bounds;
   if(w<x-65||u>x+65||h<y-65||v>y+65)continue;
   const p=g.p.map(point),idx=[];
   let cost=Infinity,nearest=0;
   for(let k=0;k<p.length;k++){
    const [u,v]=p[k];
    if(inside(p[k]))idx.push(k);
    const d=pin?Math.hypot(u-pin[0],v-pin[1]):Math.hypot(u,v);
    if(d<cost){cost=d;nearest=k}
   }
   if(!idx.length)continue;
   const start=p[Math.max(0,nearest-1)],end=p[Math.min(p.length-1,nearest+1)];
   if(!pin){
    const direction=Math.atan2(end[1]-start[1],end[0]-start[0]);
    cost+=5*(1-Math.cos(direction))+(g.junction>=0?3:0)
   }
   const item={g,p,idx,cost,nearest};
   paths.push(item);byId.set(g.id,item)
  }
  paths.sort(by);
  for(const q of [...db.controls,...db.speedObjects]){
   if(q.kind&&!special[q.kind])continue;
   const p=point(q.p);
   if(inside(p))pins.push({p,q,cost:dist(p)})
  }
  pins.sort(by);
  const choice=paths[0];
  local={paths,byId,pins,choice,inside};
  el('sdDetail').disabled=!choice;
  if(!choice){el('sdInfo').textContent='显示范围内没有可选车行道';return}
  const {g,nearest}=choice;
  el('sdDetail').dataset.key=g.id;
  const lights=pins.filter(t=>t.q.kind==='traffic_light');
  const signs=pins.filter(t=>!t.q.kind);
  const metric=['<b>R'+g.road+' · 分段 '+g.section+'</b>'];
  if(opt.sdCount)metric.push(g.count+' 条同向车道');
  if(opt.sdSpeed)metric.push('<strong>'+textSpeed(g,nearest)+'</strong>');
  if(opt.sdLights)metric.push('灯位 '+lights.length);
  const status=[];
  if(opt.sdTurns)status.push('无明示禁转记录，未连仅指缺少车道连接');
  if(opt.sdSigns&&signs.length)status.push([...new Set(signs.map(v=>v.q.name))].slice(0,3).join('、')+' 未注明单位');
  if(opt.sdLights&&lights.length)status.push('灯位按地面标记，灯色未知');
  const view='<div class="sdMetrics">'+metric.join('')+'</div>'+(opt.sdTurns?laneRows(g):'')+
   '<small>'+status.join(' · ')+'</small>';
  if(view!==drawn||!el('sdInfo').querySelector('.sdMetrics')||el('sdInfo').dataset.group!==String(g.id)){
   el('sdInfo').innerHTML=view;drawn=view;el('sdInfo').dataset.group=g.id+''
  }
  el('sdTracking').textContent=pin?'按选点查看':'就近匹配 · 可点选道路'
 }
 function draw(ctx,project,stroke,opt,cam,scale){
  if(!local)return;
  const {paths,byId,choice,pins}=local;
  const active=choice?.g.id;
  const used=[];
  ctx.save();ctx.setLineDash([]);ctx.globalAlpha=1;
  const w=ctx.canvas.width,h=ctx.canvas.height;
  function badge(p,text,col,offset=0,anchor=false,xOffset=0){
   const [u,v,z]=project(p),x=u/z,y=v/z;
   if(z<.45||x<2||x>w-2||y<4||y>h-3)return;
   const fac=cam?Math.min(1.4,Math.max(.92,w/500)):scale;
   ctx.font='600 '+(cam?11:12)*fac+'px system-ui';
   ctx.textAlign='center';ctx.textBaseline='middle';
   const b=ctx.measureText(text).width/2+6*fac,a=10*fac;
   ctx.globalAlpha=1;ctx.strokeStyle=col;ctx.lineWidth=1.1*fac;ctx.fillStyle=col;
   if(anchor){ctx.beginPath();ctx.arc(x,y,3.5*fac,0,2*Math.PI);ctx.fill()}
   for(const shift of [0,-23,23,-46,46]){
    const xx=Math.min(w-b-3,Math.max(b+3,x+fac*xOffset)),yy=y+fac*(offset+shift);
    if(yy<a+3||yy>h-a-3||used.some(([r,s,t])=>Math.abs(s-yy)<2.2*a&&Math.abs(xx-r)<b+t+4*fac))continue;
    used.push([xx,yy,b]);
    if(shift||offset||xOffset){ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(xx,yy);ctx.stroke()}
    ctx.fillStyle='#081727f5';ctx.beginPath();ctx.roundRect(xx-b,yy-a,2*b,2*a,4*fac);
    ctx.fill();ctx.stroke();ctx.fillStyle=col;ctx.fillText(text,xx,yy);break
   }
  }
  if(opt.sdAxis)for(const {g,p,idx} of paths.slice().reverse()){
   const current=g.id===active;
   stroke(p.slice(Math.max(0,idx[0]-1),idx.at(-1)+2),current?'#72d6ff':'#689ffa',current?2.6:1.5,!cam||current,g.junction<0?[]:[5,5],current?.96:g.junction<0?.84:.44)
  }
  if(opt.sdTurns&&choice){
   const marked=new Set();
   for(const t of choice.g.moves)for(const [key] of t.via){
    const branch=byId.get(key);
    if(!branch||marked.has(key))continue;
    marked.add(key);stroke(branch.p,'#c49cff',cam?2.6:3.3,true,[],.98)
   }
  }
  if(opt.sdLights)for(const {q,p} of pins)if(q.kind==='traffic_light')
   badge(p,'灯 '+q.id,'#ffe68e',-22,true);
  if(opt.sdSigns)for(const {q,p} of pins)if(q.kind!=='traffic_light')
   badge(p,special[q.kind]||q.name.replace('Stencil_SpeedLimit_','地标 '),'#ffa8d0',-19,true);
  if(opt.sdTurns&&choice){
   const seen=new Set();
   for(const t of choice.g.moves){
    const edge=byId.get(t.via[0][0]),key=t.turn+'-'+t.dst;
    if(!edge||seen.has(key))continue;
    seen.add(key);
    const offset=t.turn==='Left'?-1:t.turn==='Right'?1:0;
    const anchor=edge.p[edge.idx[Math.floor(edge.idx.length*.72)]];
    badge(anchor,turns[t.turn]+' R'+sections[t.dst].road,'#d8c2ff',-15,false,offset*(cam?55:72))
   }
  }
  if(opt.sdCount||opt.sdSpeed)for(const {g,p,idx} of paths){
   if(g.id!==active)continue;
   let list=idx.filter(i=>p[i][0]>3.5&&p[i][0]<44);
   if(!list.length)list=idx;
   const k=list[Math.floor(list.length*.5)];
   const parts=[];
   if(opt.sdCount)parts.push(g.count+' 车道');
   if(opt.sdSpeed)parts.push(textSpeed(g,k,true));
   badge(p[k],parts.join(' · '),opt.sdSpeed?'#ffc27f':'#72e6ff',-8,false,cam?0:84)
  }
  ctx.restore()
 }
 // Full-town SVG uses the same directed groups and identifiers as the recording overlays.
 const base=[310,-128,2320],canvas=el('sdTown');
 let view,drag;
 function update(){
  const [x,y,size]=view;
  canvas.setAttribute('viewBox',[x-size/2,y-size*.42,size,size*.84].join(' '));
  canvas.style.setProperty('--icon',Math.max(.12,size/670));
  canvas.style.setProperty('--line',Math.max(.9,Math.min(3,150/size))+'px')
 }
 function describe(id,center=true){
  const g=sections[id];focus=g;el('sdLampId').value='';
  const mode=g.reverse?'逆参考线':'顺参考线';
  const panel=el('sdRead');
  const source=g.moves.map(t=>'<div>车道 '+t.lane+'　'+turns[t.turn]+' → R'+sections[t.dst].road+' / '+t.outLane+
    '<br><small>路口 '+t.junction+' · 连接 '+t.connection+' · '+(t.evidence==='angle'?'几何推断 '+t.headingChange+'°':'文件 turnRelation')+
    (t.controls.length?' · 信号 '+t.controls.join('、'):'')+'</small></div>');
  const limits=g.lanes.map(lid=>'<div>车道 '+lid+'　'+g.speeds[lid].map(t=>'<strong>'+t.value+' '+t.unit+'</strong>　'+t.kph.toFixed(1)+' km/h'+
   '<br><small>从 s = '+t.s.toFixed(2)+' m 起 · '+(t.source==='lane'?'车道':'道路')+'字段</small>').join('<br>')+'</div>').join('');
  panel.innerHTML='<h3>道路 R'+g.road+' · 分段 '+g.section+'</h3><small>'+mode+' · '+g.count+' 条同向车道 · 组 '+g.id+'</small>'+
   '<h4>限速 · 参考线里程递增</h4>'+limits+'<h4>转向与车道连接</h4>'+laneRows(g)+
   '<small>未连表示同方向有其他车道接到这个出口。原图无明示禁转。</small>'+
   (source.length?'<h4>依据</h4>'+source.join(''):'')+
   '<h4>信号灯</h4><div>25 个静态灯位 · 点击地图上的黄点查看</div>';
  const via=new Set(g.moves.flatMap(t=>t.via.map(([k])=>k)));
  for(const line of canvas.querySelectorAll('[data-section]')){
   const code=Number(line.dataset.section);
   line.setAttribute('class',code===id?'sdSelected':via.has(code)?'sdOutgoing':'sdPath')
  }
  const [x,y]=g.moves.length?g.p.at(-1):g.p[Math.floor(g.p.length/2)];
  if(center){view=[x,y,Math.max(106,Math.min(420,100+g.p.length*1.35))];update()}
  el('sdRoadId').value=id;panel.scrollTop=0
 }
 function lamp(id){
  const control=db.controls.find(v=>v.id===id&&v.kind==='traffic_light');
  if(!control)return;
  const rows=sections.filter(g=>g.moves.some(t=>t.controls.includes(id)));
  if(rows.length)describe(rows[0].id,false);else el('sdRead').replaceChildren();
  const panel=el('sdRead');
  panel.insertAdjacentHTML('afterbegin','<article><h3>信号灯 '+id+'</h3><small>静态位置 · 载体道路 R'+control.road+' · 灯色未知</small>'+
   '<p>关联进口 '+rows.map(v=>'R'+v.road).join('、')+'。下列方向来自信号引用。</p>'+
   control.refs.map(v=>'<div>R'+v.road+' / '+v.lanes.join('、')+'　'+(turns[v.turn]||'未分类')+'</div>').join('')+'</article>');
  el('sdLampId').value=id;view=[...control.p,110];update();panel.scrollTop=0
 }
 function open(id){
  if(!db)return;
  if(typeof stop==='function')stop();
  if(!el('sdAtlas').open)el('sdAtlas').showModal();
  describe(id??303,id!=null);
  if(id==null){view=[...base];update()}
 }
 function initAtlas(){
  el('sdRoadId').replaceChildren(...sections.map(g=>new Option('R'+g.road+' · 分段 '+g.section+(g.reverse?' 逆向':' 顺向')+' · '+g.count+' 车道',g.id)));
  el('sdRoadId').onchange=e=>describe(+e.target.value);
  const lights=db.controls.filter(t=>t.kind==='traffic_light');
  el('sdLampId').append(...lights.map(q=>new Option('灯 '+q.id,q.id)));
  el('sdLampId').onchange=e=>{if(e.target.value)lamp(e.target.value)};
  canvas.innerHTML=sections.map(g=>'<polyline class="sdPath" data-section="'+g.id+'" points="'+g.p.join(' ')+'"><title>R'+g.road+' · '+g.count+' 车道</title></polyline>').join('')+
   lights.map(q=>'<circle data-lamp="'+q.id+'" cx="'+q.p[0]+'" cy="'+q.p[1]+'" r="4"><title>灯位 '+q.id+'</title></circle>').join('');
  el('sdDetail').onclick=e=>open(+e.currentTarget.dataset.key);
  el('sdAtlasOpen').onclick=()=>open();
  el('sdClose').onclick=()=>el('sdAtlas').close();
  el('sdWhole').onclick=()=>{view=[...base];update()};
  el('sdFocus').onclick=()=>describe(focus.id);
  el('sdLimits').onclick=()=>describe(414);
  el('sdSplit').onclick=()=>describe(187);
  el('sdNextGap').onclick=()=>{
   const gaps=db.restrictions.unlinked;
   describe((gaps.find(e=>e.src>focus.id)||gaps[0]).src)
  };
  canvas.onpointerdown=e=>{
   if(e.button!==0)return;
   drag={start:[...view],x:e.clientX,y:e.clientY,obj:e.target};canvas.setPointerCapture(e.pointerId)
  };
  canvas.onpointermove=e=>{
   if(!drag)return;
   const a=drag.x-e.clientX,b=drag.y-e.clientY;
   if(Math.hypot(a,b)<4)return;
   drag.moved=true;
   const [x,y,s]=drag.start,k=canvas.getScreenCTM().a;
   view=[x+a/k,y+b/k,s];update()
  };
  canvas.onpointerup=()=>{
   const obj=drag?.obj;
   if(obj&&!drag.moved){
    if(obj.dataset.section)describe(+obj.dataset.section,view[2]>500);
    if(obj.dataset.lamp){el('sdLampId').value=obj.dataset.lamp;lamp(obj.dataset.lamp)}
   }
   drag=null
  };
  canvas.onpointercancel=()=>{drag=null};
  canvas.onwheel=e=>{
   e.preventDefault();
   const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(canvas.getScreenCTM().inverse());
   const [x,y,size]=view,next=Math.min(3200,Math.max(26,size*Math.exp(e.deltaY*.0018)));
   view=[p.x+(x-p.x)*next/size,p.y+(y-p.y)*next/size,next];update()
  };
  if(location.hash==='#sd-town')open();
  if(location.hash==='#sd-turns')open(187);
  if(location.hash==='#sd-limits')open(414)
 }
 return {init,available,keys,prepare,draw}
})();
