/* One timestamp, a camera mosaic and one shared spatial view. Model overlays are keyed by recording + frame. */
'use strict';
const $=id=>document.getElementById(id), args=new URLSearchParams(location.search);
const cameras=['front','rear','left','right'],titles=['前视','后视','左视','右视'];
const groups=[
 ['输入',['cloud','sd','sdGrid','trace']],
 ['SD 审阅',Object.keys(SDReview.keys)],
 ['地图',['fused','history','wide']],
 ['单帧车道',['direct','sides','links','confidence','raster']],
 ['空间',['road','surface','free','blocked','outside','occ','future','divider']],
 ['交通要素',['center_line','lane_divider','edge_line','stop_line','crosswalk','direction_arrow','stop_slow_marking','traffic_control_signal','marking']]
];
const layers={
 ...SDReview.keys,
 cloud:['LiDAR','#9dcfff'],sd:['OSM 路网','#ffbe6b','经过稳像的 OSM 导航图，短虚线表示连接'],sdGrid:['SD 输入格','#f4dc70','局部导航先验的第一通道，强度大于 0.05 的格子'],trace:['里程轨迹','#a3e5bd'],
 fused:['MetisMap','#54dfff','融合后的车道和有向连接。融合图不会写回单帧观测。'],
 history:['历史记忆','#c09aff','写入当前帧之前的历史支持格'],wide:['外围候选','#8cb9cd','相机按地面外推，远处有高度误差'],
 direct:['中心线','#48ecab'],sides:['左右边界','#70ddc0'],links:['有向连接','#ff83b7','单帧车道头的有向后继'],
 confidence:['置信度','#bee89a','单帧车道存在概率，显示在地图上'],raster:['栅格拓扑','#caaeff','单帧道路栅格和无向邻接'],
 road:['道路边界','#ffcb49','由道路表面输出提取的轮廓'],surface:['道路表面','#d7a556'],blocked:['空间障碍','#ff91a8','空间分类头的障碍格'],outside:['路外','#9faabe'],free:['自由空间','#39e2ae'],occ:['当前占用','#ff536e'],
 future:['预测占用 +1 s','#ff9461','由当前模型预测一秒后占用，不读取未来帧'],divider:['虚拟分隔线','#fff4a1'],
 center_line:['中心标线','#f896c3'],lane_divider:['车道分隔线','#92dff9'],edge_line:['路缘标线','#f6a671'],
 stop_line:['停止线','#ff86a1'],crosswalk:['人行横道','#f8cd89'],direction_arrow:['箭头','#bcaff8'],
 stop_slow_marking:['地面字标','#f5c3d7'],traffic_control_signal:['信号灯','#ff8676','仅标明平面位置，缺少高度时不投影到相机'],marking:['标记区域','#a8dfb4','人行横道与方向箭头的栅格分支']
};
// Older bookmarks saved each panel separately. Keep every explicitly selected layer.
const legacyKeys=['l0','l1','l2'].filter(k=>args.has(k));
const initialLayers=args.has('layers')?args.get('layers').split(','):
 legacyKeys.length?legacyKeys.flatMap(k=>args.get(k).split(',')):
 args.get('review')==='sd'?Object.keys(SDReview.keys):['cloud','sd','fused','road','occ','free'];
if(initialLayers.includes('paint'))initialLayers.push(...groups.at(-1)[1].filter(k=>k!=='marking'));
const selected=new Set(initialLayers.filter(k=>Object.hasOwn(layers,k)));
const controls=new Map();
let catalog=[],root,record,at=0,ticket=0,playing=false,timer,last,frameCache=new Map(),origin,graph=null;
let yaw=-.43,pitch=.69,radius=30,drag,pin=null,zoom=-1;
let overhead=args.get('scene')==='top',planZoom=1,panX=0,panY=0;
const mapCanvas=$('bev');
function layerState(){
 return Object.fromEntries(Array.from(controls,([key,input])=>[key,input.checked&&!input.disabled]))
}
function buildLayers(){
 for(const [name,keys] of groups){
  const box=document.createElement('div'),title=document.createElement('strong');
  box.className='layerGroup';box.setAttribute('role','group');box.setAttribute('aria-label',name);
  title.textContent=name;box.append(title);
  for(const id of keys){
   const [text,c]=layers[id],label=document.createElement('label'),input=document.createElement('input');
   input.type='checkbox';input.id='layer-'+id;input.value=id;
   input.onchange=()=>{
    if(input.checked)selected.add(id);else selected.delete(id);
    redraw()
   };
   label.style.color=c;label.append(input,text);box.append(label);
   controls.set(id,input)
  }
  $('layers').append(box)
 }
}
function configure(g){
 const bag=!!record.topics;
 for(const [id,input] of controls){
  let available=!!g;
  if(id==='cloud')available=!bag||!!record.channels[4];
  if(id==='sd'||id==='trace')available=!bag;
  if(id==='blocked')available=!!g?.occupied;
  if(id==='outside'||id==='surface')available=!!g?.[id];
  if(Object.hasOwn(SDReview.keys,id))available=!bag&&SDReview.available();
  if(id==='sdGrid')available=!!g?.sd;
  if(id==='sides')available=!!g?.raster;
  if(id==='marking'||id==='raster'||id==='future')available=!!g?.[id];
  input.disabled=!available;
  input.checked=available&&selected.has(id);
  input.parentElement.title=!available?'当前帧没有导出此图层。Town15 原始片段可运行最新模型。':
   id==='cloud'&&bag?'当前录包缺少相机标定，点云仅在右侧地图显示':layers[id][2]||layers[id][0]
 }
 $('layers').hidden=false
}
const toXY=(i,j,n=64,m=n)=>[i*36/n-8,j*32/m-16];
// Both views use the same ego coordinates. Picking in perspective intersects
// the camera ray with this frame's ground estimate, including the local slope.
function sceneCamera(w,h,ground){
 const wide=$('range').value==='all';
 const cos=Math.cos(yaw),sin=Math.sin(yaw),up=Math.sin(pitch),ahead=Math.cos(pitch);
 const scale=Math.min(h/(wide?87:36),w/(wide?64:32))*planZoom;
 const focus=wide?11.5:8,mid=wide?11.5:10;
 const focal=Math.min(h,w*1.08)*.96,dist=radius*(wide?2.5:1);
 function project([x,y,z]){
  if(overhead)return [w/2+scale*(y-panY),h/2+scale*(mid+panX-x),1];
  if(z==null)z=ground(x,y);
  const along=(x-focus)*cos+y*sin,right=y*cos-(x-focus)*sin;
  const depth=dist+along*ahead-z*up;
  return [depth*w*.5+right*focal,depth*h*.48-(along*up+z*ahead)*focal,depth]
 }
 function pick(u,v){
  if(overhead)return [mid+panX+(h/2-v)/scale,panY+(u-w/2)/scale];
  const horizontal=(u-w/2)/focal,vertical=(h*.48-v)/focal;
  const denom=up-vertical*ahead;
  if(denom<=1e-5)return null;
  let z=0;
  for(let i=0;i<9;i++){
   const along=(dist*vertical-z*(ahead+vertical*up))/denom;
   const depth=dist+along*ahead-z*up;
   if(depth<.4)return null;
   const right=horizontal*depth,x=focus+along*cos-right*sin,y=along*sin+right*cos;
   const height=ground(x,y);
   if(Math.abs(z-height)<.0005)return [x,y];
   z=height
  }
  return null
 }
 return {project,pick,scale}
}
const palette=[[138,122,255],[53,206,255],[78,243,170],[255,205,86],[255,101,119]];
const zStops=[-1,0,.5,2,5];
const clamp01=v=>Math.max(0,Math.min(1,v));
const lut=Array.from({length:81},(_,i)=>{
 const k=Math.min(3,Math.floor(i/20)),f=i/20-k;
 const rgb=palette[k].map((v,c)=>v+(palette[k+1][c]-v)*f);
 return Array.from({length:32},(_,j)=>'rgb('+rgb.map(v=>Math.round(v*(.42+.58*j/31))).join(',')+')')
});
const mono=Array.from({length:32},(_,j)=>{const w=Math.round(60+195*j/31);return 'rgb('+w+','+w+','+w+')'});
if(['height','strength','both'].includes(args.get('points')))$('pointMode').value=args.get('points');
$('pointMode').onchange=()=>redraw();
function pointColor(v,mode,bag){
 const z=v[2],a=v[3],has=Number.isFinite(a);
 const k=z<0?0:z<.5?1:z<2?2:3;
 const level=k*20+Math.round(20*clamp01((z-zStops[k])/(zStops[k+1]-zStops[k])));
 const power=has?Math.round(31*clamp01(bag?a/255:(a-.80)/.18)):23;
 if(mode==='strength'&&has)return mono[power];
 return lut[level][mode==='height'?31:power]
}
function render(canvas,type,r,p,g,opt,base){
 const ctx=canvas.getContext('2d'),cam=type<4,orbit=!cam&&!overhead,all=$('range').value==='all';
 const w=canvas.width,h=canvas.height,sc=cam?1:Math.max(1.3,Math.min(w,h)/465);
 const cos=Math.cos(yaw),sin=Math.sin(yaw);
 const project=cam?([x,y,z])=>{
  const m=p.views[cameras[type]].matrix;
  if(z==null)z=p.ground(x,y);
  return m.map(v=>v[0]*x+v[1]*y+v[2]*z+v[3])
 }:sceneCamera(w,h,p.ground).project;
 canvas.dataset.run=g?.run||(g?'preview':'');
 ctx.save();ctx.lineCap='round';ctx.lineJoin='round';ctx.globalAlpha=1;
 ctx.fillStyle='#081420';ctx.fillRect(0,0,w,h);
 if(cam){
  if(!base){ctx.restore();canvas.dataset.frame=r.frame;return}
  ctx.drawImage(base,0,0,w,h);
  if(!p.views){ctx.restore();canvas.dataset.frame=r.frame;return}
 }
 function clip(a,b){
  const q=(.4-a[2])/(b[2]-a[2]);
  return [a[0]+q*(b[0]-a[0]),a[1]+q*(b[1]-a[1]),.4]
 }
 function stroke(points,color,size=1,arrows=false,dash=[],alpha=1){
  ctx.strokeStyle=ctx.fillStyle=color;ctx.lineWidth=sc*size;ctx.globalAlpha=alpha;ctx.setLineDash(dash);
  ctx.beginPath();
  let u=project(points[0]),arrow;
  for(let j=1;j<points.length;j++){
   const v=project(points[j]);
   if(u[2]>=.4||v[2]>=.4){
    const a=u[2]>=.4?u:clip(u,v),b=v[2]>=.4?v:clip(v,u);
    const x=a[0]/a[2],y=a[1]/a[2],dx=b[0]/b[2]-x,dy=b[1]/b[2]-y;
    ctx.moveTo(x,y);ctx.lineTo(x+dx,y+dy);
    if(arrows&&j===Math.ceil((points.length-1)*.6))arrow=[x+dx*.72,y+dy*.72,Math.atan2(dy,dx)]
   }
   u=v
  }
  ctx.stroke();ctx.setLineDash([]);
  if(arrow){ctx.save();ctx.translate(...arrow.slice(0,2));ctx.rotate(arrow[2]);ctx.scale(sc,sc);ctx.beginPath();ctx.moveTo(4,0);ctx.lineTo(-4,-3);ctx.lineTo(-3,0);ctx.lineTo(-4,3);ctx.fill();ctx.restore()}
 }
 function polygon(points){
  const list=points.map(project);
  let a=list.at(-1),started=false;
  function add(v){const x=v[0]/v[2],y=v[1]/v[2];if(started)ctx.lineTo(x,y);else ctx.moveTo(x,y);started=true}
  for(const b of list){
   if((a[2]>=.4)!==(b[2]>=.4))add(clip(a,b));
   if(b[2]>=.4)add(b);a=b
  }
  if(started)ctx.closePath()
 }
 function cells(list,n,key,opacity,m=n){
  ctx.beginPath();
  for(const v of list){
   const i=Math.floor(v/m),j=v%m;
   polygon([toXY(i,j,n,m),toXY(i+1,j,n,m),toXY(i+1,j+1,n,m),toXY(i,j+1,n,m)])
  }
  ctx.globalAlpha=opacity;ctx.fillStyle=layers[key][1];ctx.fill()
 }
 if(!cam){
  const extent=100;
  for(let j=-extent;j<=extent;j+=5){
   stroke([[-extent,j,0],[extent,j,0]],'#233b50',.74);
   stroke([[j,-extent,0],[j,extent,0]],'#233b50',.74)
  }
  stroke([[-8,-16],[28,-16],[28,16],[-8,16],[-8,-16]],'#32859d',.95,false,[7,7]);
  if(all)stroke([[-32,-32],[55,-32],[55,32],[-32,32],[-32,-32]],'#60869d',.95,false,[10,8])
 }
 if(g){
  if(opt.sdGrid)cells(g.sd,32,'sdGrid',.44);
  if(opt.raster&&g.raster){
   const {size,nodes,edges,roads}=g.raster;
   cells(roads,size,'raster',.16);
   for(const [a,b] of edges)stroke([nodes[a].slice(0,2),nodes[b].slice(0,2)],layers.raster[1],.85,false,[],.85)
  }
  if(opt.marking&&g.marking){
   const {shape:[n,m],masks}=g.marking;
   for(const mask of masks)cells(mask,n,'marking',.55,m)
  }
  if(opt.future)cells(g.future,64,'future',.55);
  if(opt.history)cells(g.history,32,'history',cam?.22:.35);
  if(opt.surface)cells(g.surface,64,'surface',.25);
  if(opt.blocked)cells(g.occupied,64,'blocked',.55);
  if(opt.outside)cells(g.outside,64,'outside',.26);
  if(opt.free)cells(g.free,64,'free',.35);
  if(opt.occ)cells(g.occupancy,64,'occ',.74);
  if(opt.divider)cells(g.divider,64,'divider',.76)
 }
 if(opt.cloud){
  const dots=orbit||cam?[]:null,mode=p.hasPower?$('pointMode').value:'height';
  function dot(v,x,y,d){
   const s=cam?2:orbit?Math.min(6,2+45/d):3;
   ctx.fillStyle=pointColor(v,mode,!!record.topics);
   ctx.fillRect(x-.5*s,y-.5*s,s,s)
  }
  ctx.globalAlpha=.9;
  for(const v of p.points){
   const [u,t,d]=project(v),x=u/d,y=t/d;
   if(d<.4||x<0||x>=w||y<0||y>=h)continue;
   if(dots)dots.push([v,x,y,d]);else dot(v,x,y,d)
  }
  if(dots)for(const q of dots.sort((a,b)=>b[3]-a[3]))dot(...q)
 }
 if(opt.sd)for(const v of r.roads)stroke(v.p,layers.sd[1],v.link?1.2:1.75,true,v.link?[5,5]:[9,3],.92);
 if(opt.trace&&r.odom){
  const {x_m:x,y_m:y,yaw_rad:t}=r.odom,c=Math.cos(t),s=Math.sin(t);
  const path=record.frames.slice(0,at+1).map(({odom:v})=>[(v.x_m-x)*c+(v.y_m-y)*s,(v.y_m-y)*c-(v.x_m-x)*s]);
  if(path.length>1)stroke(path,layers.trace[1],1.8,false,[5,5])
 }
 if(g){
  if(opt.wide)for(const v of g.wide)stroke(v.p,layers.wide[1],1,false,[6,5],.7);
  for(const v of g.vectors){
   if(!opt[v.kind]||!v.points.length)continue;
   const c=layers[v.kind][1];
   if(v.geometry==='Point'||v.kind==='traffic_control_signal'){
    if(!cam){
     const [x,y,d]=project(v.points[0].slice(0,2));
     if(d>.4){ctx.globalAlpha=1;ctx.beginPath();ctx.arc(x/d,y/d,4*sc,0,2*Math.PI);ctx.strokeStyle=c;ctx.lineWidth=2*sc;ctx.stroke()}
    }
   }else stroke(v.points,c,1.8)
  }
  if(opt.road)for(const v of Projection.regions(g))stroke(v.p,layers.road[1],v.supported?2.1:1.2,false,[],v.supported?1:.58);
  function successors(set,color,alpha){
   const byId=new Map(set.lanes.map(l=>[l.id,l.p]));
   for(const [a,b] of set.edges)stroke([byId.get(a).at(-1),byId.get(b)[0]],color,1.35,true,[],alpha)
  }
  if(opt.fused){
   for(const v of g.fused.lanes)stroke(v.p,layers.fused[1],1.66,true);
   successors(g.fused,'#a4b5ff',.87)
  }
  if(opt.links)successors(g.lanes,layers.links[1],1);
  for(const v of g.lanes.lanes){
   if(opt.sides&&v.left&&v.right)for(const p of [v.left,v.right])stroke(p,layers.sides[1],1,false,[4,6],.86);
   if(opt.direct)stroke(v.p,layers.direct[1],1.75,true,opt.fused?[7,5]:[]);
   if(opt.confidence&&!cam){
    const [x,y,d]=project(v.p[Math.floor(v.p.length/2)]);
    if(d>.4){
     ctx.globalAlpha=1;ctx.font='600 '+(10*sc)+'px system-ui';
     ctx.fillStyle='#071523ec';ctx.fillRect(x/d-15*sc,y/d-7*sc,30*sc,14*sc);
     ctx.fillStyle=layers.confidence[1];ctx.textAlign='center';ctx.fillText(Math.round(v.s*100)+'%',x/d,y/d+3*sc)
    }
   }
  }
 }
 SDReview.draw(ctx,project,stroke,opt,cam,sc);
 if(!cam&&!record.topics)MetisVan.draw(ctx,project);
 if(pin&&(!cam||!record.topics)){
  const [u,t,d]=project(pin);
  if(d>.4){ctx.beginPath();ctx.arc(u/d,t/d,sc*7,0,Math.PI*2);ctx.globalAlpha=1;ctx.strokeStyle='#071522';ctx.lineWidth=sc*4;ctx.stroke();ctx.strokeStyle='white';ctx.lineWidth=sc*2;ctx.stroke()}
 }
 ctx.restore();canvas.dataset.frame=r.frame
}
async function read(url,json=true){
 const res=await fetch(url,{cache:'no-store'});
 if(!res.ok)throw Error('读取失败 '+res.status+' · '+url);
 return json?res.json():res.arrayBuffer()
}
function stop(){
 playing=false;clearTimeout(timer);$('play').textContent='▶ 播放'
}
function fail(e){
 stop();$('stat').textContent=e.message;console.error(e)
}
function chooseView(i){
 zoom=i;$('cams').classList.toggle('zoom',i!==-1);
 cameras.forEach((v,k)=>$(v).parentElement.classList.toggle('main',i===k));
 $('all').classList.toggle('active',i===-1)
}
for(const [i,name] of cameras.entries()){
 const parent=document.createElement('div'),c=document.createElement('canvas'),label=document.createElement('span');
 parent.className='camera';c.id=name;c.width=480;c.height=270;parent.append(c,label);
 parent.onclick=()=>chooseView(zoom===i?-1:i);$('cams').append(parent)
}
$('all').onclick=()=>chooseView(-1);
function sub(id){
 if(id.startsWith('bag-'))return 'bag';
 return id.split('-')[0]
}
function options(selected){
 const group=$('group').value,filter=$('search').value.trim().toLowerCase();
 const clips=catalog.filter(v=>(v.group===group||group==='train'&&['scale','expert'].includes(v.group))&&
  (v.id+' '+v.title).toLowerCase().includes(filter));
 $('amount').textContent=clips.length.toLocaleString()+' 段';
 $('clip').replaceChildren(...clips.map(v=>new Option((v.group==='bag'?v.title:v.id+' · '+v.title)+'　'+v.count+(v.group==='bag'?' 消息':' 帧'),v.id)));
 if(clips.some(v=>v.id===selected))$('clip').value=selected;
 return clips
}
function decode(i){
 const job=record.run?.ready>i?record.run:null,key=(job?.id||'raw')+'-'+i;
 if(frameCache.has(key))return frameCache.get(key);
 const r=record.frames[i],id=record.id,views=record.views,sample=graph?.get(r.frame);
 const req=(async()=>{
  const [buf,rig,g]=await Promise.all([read('/api/xyzi/'+id+'/'+r.index,false),
   sample?Projection.get(sample.tag):null,job?read('/api/runs/'+job.id+'/'+i):sample]);
  const size=new Uint32Array(buf,0,5);
  let cursor=20;
  const arr=Array.from(size.slice(0,4),n=>{
   const end=cursor+n,data=buf.slice(cursor,end);cursor=end;
   return n?createImageBitmap(new Blob([data])):null
  });
  const imgs=await Promise.all(arr);
  if(buf.byteLength!==cursor+16*size[4])throw Error('点云帧长度不符');
  const xyz=new Float32Array(buf.slice(cursor)),points=[];
  for(let k=0;k<xyz.length;k+=4)points.push([xyz[k],xyz[k+1],xyz[k+2],xyz[k+3]]);
  if(rig&&(rig.meta.frame!==r.frame||points.length!==rig.meta.points||Math.abs(r.t-rig.meta.time)>.003))throw Error('观测与推理时间不一致');
  if(job&&(g.run!==job.id||g.step!==job.step||g.index!==i||g.tag!==id+'-'+r.frame||
    g.frame!==r.frame||Math.abs(r.t-g.time)>.003||g.terrain.points!==points.length))throw Error('推理版本或录制帧不匹配');
  const ground=rig?.ground||(g?.terrain?.mm?Projection.heightField(g.terrain.mm,g.terrain.plane):()=>0);
  return {r,imgs,p:{views,points,ground,hasPower:points.some(v=>Number.isFinite(v[3]))},g}
 })();
 frameCache.set(key,req);
 if(frameCache.size>10)frameCache.delete(frameCache.keys().next().value);
 return req
}
function redraw(){
 if(!last)return;
 const {r,p,imgs,g}=last;
 if(record.hasOutput!==!!g){configure(g);record.hasOutput=!!g}
 const o=layerState();
 $('pointKey').hidden=!o.cloud||!p.points.length;
 const mode=p.hasPower?$('pointMode').value:'height';
 $('pointMode').hidden=!p.hasPower;
 $('heightScale').hidden=mode==='strength';
 $('powerScale').innerHTML=!p.hasPower?'仅高度 · 缺少强度字段':mode==='height'?'Z / m':
  '强度 '+(record.topics?'0 <i></i> 255':'0.80 <i></i> 0.98');
 SDReview.prepare(r,o,pin,$('range').value==='all');
 cameras.forEach((k,i)=>{
  const el=$(k),im=imgs[i];
  if(im&&(el.width!==im.width||el.height!==im.height)){el.width=im.width;el.height=im.height}
  render(el,i,r,p,g,o,im);
  el.nextElementSibling.textContent=(record.topics?record.channels[i]||'空通道':titles[i])+(im?'':' · 无消息')
 });
 drawScene(o);
 $('clear').disabled=!pin;
 $('position').textContent=pin?'前向 '+pin[0].toFixed(2)+' m　右向 '+pin[1].toFixed(2)+' m'+(g?'　单帧 '+MapArt.nearest(g.lanes,...pin)+'　融合 '+MapArt.nearest(g.fused,...pin):''):'点击地图定位 · 网格间距 5 m';
 const lanes=o.fused?g?.fused:(o.direct||o.sides||o.links||o.confidence)?g?.lanes:null;
 $('summary').textContent=lanes?(o.fused?'融合 ':'单帧 ')+lanes.lanes.length+' 车道 · '+lanes.edges.length+' 连接':
  record.topics?'点云原坐标':!$('sdPanel').hidden?'SD 审阅 · 未接入模型':o.sdGrid?'SD 输入 · '+g.sd.length+' 格':o.sd?'SD 路网 · OSM':g?'更新 '+(g.step??record.step).toLocaleString():'传感器';
 $('range').title=$('range').value==='all'?'前 55 后 32 左右各 32 米':'前 28 后 8 左右各 16 米'
}
function drawScene(options=layerState()){
 if(!last)return;
 const box=mapCanvas.getBoundingClientRect(),ratio=Math.max(1.5,Math.min(devicePixelRatio||1,2));
 const w=Math.round(box.width*ratio),h=Math.round(box.height*ratio);
 if(!w||!h)return;
 if(mapCanvas.width!==w||mapCanvas.height!==h){mapCanvas.width=w;mapCanvas.height=h}
 render(mapCanvas,4,last.r,last.p,last.g,options);
 mapCanvas.dataset.scene=overhead?'top':'3d'
}
new ResizeObserver(()=>drawScene()).observe($('stage'));
function timeLine(){
 const f=record.frames,t=f[0].t,dt=Math.max(1e-6,f.at(-1).t-t);
 const line=(v,c)=>'<polyline fill="none" stroke="'+c+'" stroke-width="1.7" points="'+v.join(' ')+'"/>';
 let paths='';
 if(record.topics){
  for(let k=0;k<5;k++)if(record.channels[k])paths+=line(f.filter(r=>r.delays[k]===0).flatMap(r=>[[1200*(r.t-t)/dt,12*k+2],[1200*(r.t-t)/dt,12*k+9],[1200*(r.t-t)/dt,12*k+2]]),k===4?'#67b9f1':'#45bda9')
 }else{
  const peak=f.reduce((h,r)=>Math.max(h,r.speed),1);
  paths=line(f.map(r=>[1200*(r.t-t)/dt,57-50*r.speed/peak]),'#52dfbf')+
   line(f.map(r=>[1200*(r.t-t)/dt,31-Math.min(26,Math.max(-26,r.gyro*55))]),'#ecad5b')
 }
 $('trace').innerHTML=paths+'<line id="needle" x1="0" y1="0" x2="0" y2="62" stroke="white" stroke-width="2"/>'
}
function details(){
 const {r,p,g}=last,f=record.frames,sec=r.t-f[0].t,duration=f.at(-1).t-f[0].t;
 $('needle').setAttribute('transform','translate('+(1200*sec/Math.max(.000001,duration))+' 0)');
 $('pos').value=at;$('frame').textContent=(at+1)+' / '+f.length;$('clock').textContent=sec.toFixed(2)+' / '+duration.toFixed(2)+' s';
 $('stamp').textContent=(record.topics?'消息组 ':'帧 ')+r.frame+' · '+r.t.toFixed(3)+' s';
 $('tele').replaceChildren();
 const a=[['车外回波',p.points.length.toLocaleString()+' 点'],['时钟偏差上限',Math.max(...r.delays.filter(v=>v!==null).map(Math.abs)).toFixed(2)+' ms']];
 if(record.topics){a[0][0]='点云';a.push(['已选话题',record.channels.filter(Boolean).length+' / '+record.topics.length],['当前时间',sec.toFixed(3)+' s'])}
 else a.push(['车速',(r.speed*3.6).toFixed(1)+' km/h'],['角速度',(r.gyro*180/Math.PI).toFixed(2)+' °/s']);
 for(const [k,v] of a){const d=document.createElement('div'),s=document.createElement('small'),b=document.createElement('b');s.textContent=k;b.textContent=v;d.append(s,b);$('tele').append(d)}
 $('topics').replaceChildren();
 record.channels.forEach((v,i)=>{if(!v)return;const n=document.createElement('span');n.textContent=v+'　'+(r.delays[i]===null?'缺帧':r.delays[i]+' ms');$('topics').append(n)});
 const step=g?.step??record.step;
 if(g?.events){
  const e=g.events, arrivals=e.versions.flatMap(v=>v.arrivals);
  const hidden=['前视','左视','右视','后视','LiDAR'].filter((_,i)=>!arrivals.some(([m,t])=>m===i&&t===e.read));
  $('topics').textContent='模拟延迟 · 读取 +'+e.read/1000+' ms · '+e.versions.length+' 批发布 · 补写 '+arrivals.filter(a=>a[1]>e.read).length+' 条 · '+(hidden.length?'本帧未到 '+hidden.join('、'):'五路已到')+' · 图像与点云显示原始录制'
 }
 $('model').textContent=g?'更新 '+step.toLocaleString()+(graph?' · 抽样':' · 整段推理'):
  record.run?'当前帧暂未推理':'原始录制';
 $('predict').hidden=record.id!=='dev-308'||!!record.run||r.frame<25822||r.frame>25884;
 const idx=(r.frame-25822)/2;
 $('predict').href=graph?root+'projection.html?layout=desk&at='+idx+(step===51840?'&step=51840':''):'?clip='+(catalog.some(c=>c.id==='model-51840')?'model-51840':'model-live')+'&at='+idx;
 $('predict').textContent=graph?'查看当前帧的三张独立地图 ↗':'查看该帧模型抽样 ↗';
 $('desk').href=graph?$('predict').href:root+'projection.html?layout=desk';
 $('desk').textContent=graph?'三图溯源 ↗':'三图示例 ↗';
 $('stat').textContent=g?'OSM 为模型先验，扩展 SD 仅供审阅。相机按'+(g.terrain?.approximate?'零高度近似':'估计地面')+'投影，未做逐像素遮挡处理。':
  record.topics?'按录包时间播放。点云按所在坐标系显示，未接入外参。最多呈现前四路相机和首路点云。':
  '原始录制。地图按自车零高度近似投影。物体标记表示静态地图锚点，未按可见性过滤。';
 progress()
}
async function show(i,seq=ticket){
 if(!record)return;
 const k=Math.max(0,Math.min(record.frames.length-1,Math.trunc(i)||0));
 const pending=decode(k);
 for(let j=1;j<=3&&k+j<record.frames.length;j++)decode(k+j).catch(()=>{});
 const frame=await pending;
 if(seq!==ticket)return;
 at=k;last=frame;redraw();details();$('inspect').hidden=false;document.querySelector('.board').style.visibility='';
 if(playing){
  if(k===record.frames.length-1){
   if(!$('loop').checked){stop();return}
   timer=setTimeout(play,100);return
  }
  const delta=(record.frames[k+1].t-origin.t)*1000/origin.rate;
  timer=setTimeout(()=>show(k+1,seq).catch(fail),Math.max(0,origin.wall+delta-performance.now()))
 }
}
function jump(i){stop();if(record)show(i,++ticket).catch(fail)}
function play(){
 if(!record||!last)return;
 stop();playing=true;$('play').textContent='Ⅱ 暂停';
 const start=at===record.frames.length-1?0:at;
 origin={t:record.frames[start].t,wall:performance.now(),rate:Number($('speed').value)};
 show(start,++ticket).catch(fail)
}
let poll;
const running=r=>r&&['loading','running'].includes(r.phase);
function notice(msg=''){
 $('busy').textContent=msg;$('busy').hidden=!msg
}
function progress(){
 const job=record?.run,active=!!running(job);
 $('compute').hidden=!job;
 $('run').hidden=!!record?.topics;$('run').disabled=!record||active||!!record.requesting;
 $('run').textContent=active?'推理中…':graph?'▶ 运行完整片段':'▶ 运行最新模型';
 if(!job)return;
 const phase={loading:'加载模型',running:'逐帧推理',done:'推理完成',cancelled:'已取消',error:'推理失败',interrupted:'已中断'};
 $('computeLabel').textContent='CPU · '+phase[job.phase];
 $('compute').toggleAttribute('data-error',job.phase==='error');
 $('computeProgress').value=job.ready/job.total;
 $('computeText').textContent=(job.step?'更新 '+job.step.toLocaleString()+'　':'')+job.ready+' / '+job.total+' 帧　'+
  (job.elapsed||0).toFixed(1)+' s'+(job.latest?'':' · 已有更新的权重')+(job.error?' · '+job.error:'');
 $('jumpReady').hidden=!job.ready||at<job.ready;
 $('cancel').hidden=!active
}
function observe(info,job){
 if(info!==record)return;
 if(job.tag!==info.id||job.total!==info.frames.length)throw Error('模型缓存与片段不一致');
 info.run=job;progress();clearTimeout(poll);
 if(running(job)){
  const refresh=async()=>{
   if(info!==record||info.run!==job)return;
   try{
    const next=await read('/api/runs/'+job.id);
    if(info!==record||info.run!==job)return;
    notice();observe(info,next);
    if(!playing&&last&&!last.g&&at<next.ready)jump(at)
   }catch(e){
    if(info===record){notice(e.message+'，正在重新连接');poll=setTimeout(refresh,4000)}
   }
  };
  poll=setTimeout(refresh,1300)
 }
}
async function act(path){
 const res=await fetch('/api/'+path,{method:'POST',headers:{'X-Metis-Action':'replay'}});
 if(!res.ok)throw Error('推理请求失败 '+res.status);
 return res.json()
}
$('run').onclick=async()=>{
 if(!record)return;
 let info=record;
 try{
  stop();ticket++;notice();
  if(graph){
   const start=last?.r.index||0;
   $('search').value='';$('group').value='dev';options(info.id);
   const tag=info.id;
   await loadClip(tag,start);
   if(record?.key!==tag)return;
   info=record
  }
  info.requesting=true;progress();
  const job=await act('infer/'+info.id);
  if(info!==record)return;
  if(job.busy){
   notice('CPU 正在处理 '+job.busy.tag+'，请在完成后重试。');
   const a=document.createElement('a');
   a.href='?clip='+job.busy.tag+'&run='+job.busy.id;a.textContent='查看进度 ↗';$('busy').append(a);
   return
  }
  stop();const seq=++ticket;
  observe(info,job);frameCache.clear();
  await show(at,seq)
 }catch(e){if(info===record)notice(e.message)}
 finally{if(info){info.requesting=false;progress()}}
};
$('jumpReady').onclick=()=>jump(Math.max(0,record.run.ready-1));
$('cancel').onclick=async()=>{
 const info=record;
 try{await act('cancel/'+info.run.id)}
 catch(e){if(info===record)notice(e.message)}
};
$('maps').onclick=e=>{e.preventDefault();$('sources').showModal()};
$('dismiss').onclick=()=>$('sources').close();
if(location.hash==='#maps')$('sources').showModal();
async function loadClip(id,start=0,pinned=null){
 if(!id)return;
 const seq=++ticket;
 clearTimeout(poll);stop();last=record=null;notice();progress();$('layers').hidden=true;
 $('inspect').hidden=true;$('predict').hidden=true;$('stamp').textContent='读取中';
 document.querySelector('.board').style.visibility='hidden';frameCache=new Map();graph=null;pin=null;
 $('stat').textContent='载入 '+id+' 的录制和时间戳…';$('model').textContent='读取中';
 const isModel=id.startsWith('model-'),tag=isModel?'dev-308':id;
 const infer=!isModel&&!id.startsWith('bag-');
 if(pinned&&!/^[a-f0-9]{32}$/.test(pinned))throw Error('无效的推理版本');
 const [info,m,job]=await Promise.all([read('/api/clip/'+tag),
  isModel?read(id==='model-51840'?'/junction-51840.json':'/junction.json'):null,
  !infer?null:pinned?read('/api/runs/'+pinned):read('/api/infer/'+tag).then(v=>v.run)]);
 if(seq!==ticket)return;
 info.frames.forEach((r,i)=>r.index=i);
 if(m){
  if(m.tag!==info.id)throw Error('模型片段与录制不匹配');
  graph=new Map(m.frames.map(r=>[r.frame,r]));
  info.frames=info.frames.filter(r=>graph.has(r.frame));
  if(info.frames.length!==m.frames.length||info.frames.some(r=>!graph.get(r.frame).occupancy))throw Error('缺少逐帧输出');
  info.step=m.step
 }
 record=info;record.key=id;at=0;
 $('pos').max=info.frames.length-1;
 $('info').textContent=info.topics?'消息时间线 · 相机与点云使用最近已到达的消息，超过 150 ms 留空。':'青线为车速，橙线为角速度。点击曲线跳转，方向键单步，空格播放。';
 if(job)observe(info,job);
 timeLine();await show(start,seq)
}
function setScene(top){
 overhead=top;drag=null;
 for(const [id,active] of [['oblique',!top],['overhead',top]]){
  $(id).classList.toggle('active',active);$(id).setAttribute('aria-pressed',String(active))
 }
 $('sceneHint').textContent=(top?'车头朝上 · 拖动平移':'拖动旋转')+' · 滚轮缩放';
 drawScene()
}
$('oblique').onclick=()=>setScene(false);
$('overhead').onclick=()=>setScene(true);
function cameraNow(){
 return sceneCamera(mapCanvas.width,mapCanvas.height,last.p.ground)
}
function pointer(e){
 const box=mapCanvas.getBoundingClientRect();
 return [(e.clientX-box.left)*mapCanvas.width/box.width,(e.clientY-box.top)*mapCanvas.height/box.height]
}
let moved=false;
mapCanvas.onclick=e=>{
 if(!last||moved)return;
 const pt=cameraNow().pick(...pointer(e));
 if(!pt||pt[0]<-32||pt[0]>55||Math.abs(pt[1])>32){
  $('position').textContent='请在地图范围内选取地面位置';return
 }
 stop();ticket++;pin=pt;redraw()
};
mapCanvas.onpointerdown=e=>{
 if(!last||!e.isPrimary||e.button!==0)return;
 moved=false;
 drag={x:e.clientX,y:e.clientY,yaw,pitch,panX,panY,units:mapCanvas.width/mapCanvas.getBoundingClientRect().width/cameraNow().scale};
 mapCanvas.setPointerCapture(e.pointerId)
};
mapCanvas.onpointermove=e=>{
 if(!drag||!e.isPrimary)return;
 const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
 if(!moved&&Math.hypot(dx,dy)<4)return;
 moved=true;
 if(overhead){
  panX=Math.max(-43.5,Math.min(43.5,drag.panX+dy*drag.units));
  panY=Math.max(-32,Math.min(32,drag.panY-dx*drag.units))
 }else{
  yaw=drag.yaw+dx*.008;pitch=Math.min(1.55,Math.max(.1,drag.pitch+dy*.008))
 }
 drawScene()
};
mapCanvas.onlostpointercapture=()=>{drag=null};
mapCanvas.onwheel=e=>{
 if(!last)return;
 e.preventDefault();
 const factor=Math.exp(.001*e.deltaY*(e.deltaMode===1?16:1));
 if(overhead)planZoom=Math.max(.5,Math.min(6,planZoom/factor));
 else radius=Math.max(5,Math.min(110,radius*factor));
 drawScene()
};
function resetPlan(){planZoom=1;panX=panY=0}
$('home').onclick=()=>{
 if(overhead)resetPlan();else{yaw=-.43;pitch=.69;radius=30}
 drawScene()
};
$('clear').onclick=()=>{pin=null;redraw()};
$('range').onchange=()=>{resetPlan();radius=30;redraw()};
$('pos').oninput=e=>jump(+e.target.value);
$('play').onclick=()=>{if(playing){stop();ticket++}else play()};
$('prev').onclick=()=>jump(at-1);$('next').onclick=()=>jump(at+1);
$('trace').onclick=e=>{
 if(!record)return;
 const b=$('trace').getBoundingClientRect(),f=record.frames,target=(e.clientX-b.left)/b.width*(f.at(-1).t-f[0].t)+f[0].t;
 jump(f.reduce((a,v,i)=>Math.abs(v.t-target)<Math.abs(f[a].t-target)?i:a,0))
};
$('speed').onchange=()=>{if(playing)play()};
document.onkeydown=e=>{
 if($('sources').open||$('sdAtlas').open||e.target.matches('input,select,button'))return;
 if(e.key==='ArrowRight')jump(at+1);else if(e.key==='ArrowLeft')jump(at-1);
 else if(e.key===' '){e.preventDefault();if(!e.repeat)$('play').click()}
};
$('clip').onchange=()=>loadClip($('clip').value).catch(fail);
$('group').onchange=()=>{$('search').value='';options();$('clip').onchange()};
let searchTimer;
$('search').oninput=()=>{clearTimeout(searchTimer);searchTimer=setTimeout(()=>{if(options($('clip').value).length&&$('clip').value!==record?.key)$('clip').onchange()},300)};
function shiftClip(k){
 const s=$('clip');if(!s.options.length)return;
 s.selectedIndex=(s.selectedIndex+k+s.options.length)%s.options.length;s.onchange()
}
$('prior').onclick=()=>shiftClip(-1);$('after').onclick=()=>shiftClip(1);
function bookmark(){
 const q=new URLSearchParams({clip:record.key,at,zoom,range:$('range').value,orbit:[yaw,pitch,radius].map(v=>v.toFixed(4)).join(',')});
 if(record.run)q.set('run',record.run.id);
 q.set('points',$('pointMode').value);
 q.set('scene',overhead?'top':'3d');
 q.set('plan',[planZoom,panX,panY].map(v=>v.toFixed(4)).join(','));
 q.set('layers',Object.keys(layers).filter(k=>selected.has(k)).join(','));
 if(pin)q.set('pin',pin.map(v=>v.toFixed(3)).join(','));
 return location.origin+location.pathname+'?'+q
}
$('copy').onclick=async()=>{
 if(!last)return;
 stop();ticket++;const link=bookmark();history.replaceState(null,'',link);
 try{await navigator.clipboard.writeText(link);$('copy').textContent='已复制'}
 catch{$('copy').textContent='链接已写入地址栏'}
 setTimeout(()=>$('copy').textContent='复制当前帧链接',2300)
};
async function start(){
 buildLayers();setScene(overhead);
 const [list]=await Promise.all([read('/api/clips'),SDReview.init()]);
 catalog=[{id:'model-51840',group:'model',title:'固定权重',count:32},{id:'model-live',group:'model',title:'最新抽样',count:32},...list.clips];
 if(list.fullACS){
  catalog=catalog.filter(c=>c.id!=='model-51840');
  const version=list.asyncACS?'E7':'E6';
  document.title='METIS '+version+' · 全量开发者回放';
  document.querySelector('header b').textContent=version+' 全量回放';
  $('probe').href='http://127.0.0.1:32792/';$('probe').textContent='E4 / E6 短对照 ↗'
 }
 root=list.viewer;$('train').href=root;
 const fit=catalog.filter(v=>['expert','scale'].includes(v.group));
 $('total').textContent='训练集 '+fit.length.toLocaleString()+' 段 · '+fit.reduce((n,v)=>n+v.count,0).toLocaleString()+' 帧';
 const id=args.get('clip')||'scale-0';$('group').value=['scale','expert'].includes(sub(id))?'train':sub(id);options(id);
 if($('clip').value!==id)throw Error('未找到片段 '+id);
 chooseView(args.has('zoom')&&[0,1,2,3].includes(+args.get('zoom'))?+args.get('zoom'):-1);
 if(args.get('range')==='all')$('range').value='all';
 await loadClip(id,Number(args.get('at')||(sub(id)==='model'?7:id==='scale-0'?75:0)),args.get('run'));
 const v=(args.get('orbit')||'').split(',').map(Number),point=(args.get('pin')||'').split(',').map(Number);
 if(v.length===3&&v.every(Number.isFinite)&&v[2]>=5&&v[2]<=110)[yaw,pitch,radius]=v;
 const plan=(args.get('plan')||'').split(',').map(Number);
 if(plan.length===3&&plan.every(Number.isFinite)&&plan[0]>=.5&&plan[0]<=6&&Math.abs(plan[1])<=43.5&&Math.abs(plan[2])<=32)
  [planZoom,panX,panY]=plan;
 if(point.length===2&&point.every(Number.isFinite))pin=point;
 redraw()
}
start().catch(fail);
