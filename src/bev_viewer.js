'use strict';

const byId = id => document.getElementById(id);
const labels = {ready:'待开始', loading:'载入车辆与相机', driving:'驾驶中', stopping:'正在停止', stopped:'已停止',
  complete:'配送完成', stalled:'车辆停滞', left_drivable_lane:'离开车道', collision:'检测到碰撞', timeout:'任务超时', error:'启动失败'};
const maneuvers = {follow:'导航 · 继续行驶',left:'导航 · 左转',right:'导航 · 右转',stop:'导航 · 接近配送点'};
const sources = {learned:'模型轨迹跟踪',lidar_guard:'LiDAR 制动保护',stale_sensor_stop:'传感器超时保护'};
const colors = {text:'#a8bacc',grid:'#2c3b4a',path:'#59ebc0',ego:'#e7eef4',now:'#bdc7d3'};
const layerLabels = {learned:'预测中心线连接',topology:'近地回波与连通边',height:'最高回波 · 低蓝高橙',lidar:'模型 LiDAR 输入'};
const params = new URLSearchParams(window.location.search);
const pinnedRun = params.get('run');
let state = {}, data = null, view = 'chase', layer = 'learned', imageKey = '', counter = 0, pending = false;
let network = null, scene = null, roadLayer = 'osmMap', followRoad = true, showExample = params.get('sample')==='1';
let example = null, nextExampleAt = 0;
let sendingCommand = false, connected = false;

function metric(value, unit, digits=1) {
  return Number.isFinite(value) ? `${value.toFixed(digits)} ${unit}` : '—';
}

function canvasContext(id) {
  const canvas = byId(id);
  const {width,height} = canvas.getBoundingClientRect();
  if (!width || !height) return null;
  const scale = Math.min(devicePixelRatio || 1, 2);
  const pixels = [Math.round(width*scale), Math.round(height*scale)];
  if (canvas.width !== pixels[0] || canvas.height !== pixels[1]) [canvas.width, canvas.height] = pixels;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(scale,0,0,scale,0,0);
  ctx.clearRect(0,0,width,height);
  ctx.font = '12px system-ui,sans-serif';
  return {ctx,width,height};
}

function line(ctx,x1,y1,x2,y2) {
  ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
}

function waiting(ctx,width,height,message='等待模型推理') {
  ctx.fillStyle=colors.text; ctx.textAlign='center'; ctx.fillText(message,width/2,height/2);
}

function plotPath(ctx,points) {
  ctx.beginPath();
  points.forEach(([x,y],index)=>{if(index===0) ctx.moveTo(x,y);else ctx.lineTo(x,y);});
}

function drawNavigation(snapshot) {
  const surface=canvasContext('routePlot'); if(!surface) return;
  const {ctx,width,height}=surface;
  const roads=roadLayer==='osmMap'?network?.roads:scene?.roads;
  if(!network||!roads){waiting(ctx,width,height,'等待道路网络');return;}
  const path=network.planned;
  const nav=snapshot?.navigation?.route_id===network.route_id?snapshot.navigation:null;
  const following=followRoad&&nav;
  const [lat,lon]=following?[nav.latitude,nav.longitude]:path[Math.floor(path.length/2)];
  const northScale=111195,eastScale=northScale*Math.cos(lat*Math.PI/180);
  const side=following?84:280;
  const scale=Math.min((width-38)/side,(height-40)/side);
  const [cx,cy]=[width/2,height/2];
  const xy=(right,forward)=>[cx+right*scale,cy-forward*scale];
  const angle=nav?.heading_rad||0,c=Math.cos(angle),s=Math.sin(angle);
  const project=([a,b])=>{
    const east=(b-lon)*eastScale,north=(a-lat)*northScale;
    return following?xy(c*east-s*north,s*east+c*north):xy(east,north);
  };
  if(following){
    const span=side*scale/2;
    ctx.save();ctx.beginPath();ctx.rect(cx-span,cy-span,2*span,2*span);ctx.clip();
    ctx.strokeStyle='#243440';ctx.lineWidth=1;
    for(let n=-40;n<=40;n+=10){line(ctx,...xy(n,-42),...xy(n,42));line(ctx,...xy(-42,n),...xy(42,n));}
  }
  ctx.lineJoin='round';ctx.lineCap='round';
  for(const road of roads){
    const points=road.points.map(project);
    if(following&&!points.some(([x,y])=>Math.abs(x-cx)<47*scale&&Math.abs(y-cy)<47*scale))continue;
    ctx.strokeStyle=road.junction||road.connector?'#c39166':'#526c86';
    ctx.lineWidth=roadLayer==='osmMap'?1.9:1.2;
    plotPath(ctx,points);ctx.stroke();
  }
  ctx.strokeStyle=colors.path;ctx.lineWidth=3;
  if(roadLayer==='sceneMap')ctx.setLineDash([5,4]);
  plotPath(ctx,path.map(project));ctx.stroke();ctx.setLineDash([]);
  if(nav){
    const east=(nav.longitude-lon)*eastScale,north=(nav.latitude-lat)*northScale;
    const ego=(x,y)=>following?xy(y,x):xy(east+s*x+c*y,north+c*x-s*y);
    const [xmin,xmax]=snapshot.bev.x_m,[ymin,ymax]=snapshot.bev.y_m;
    plotPath(ctx,[[xmin,ymin],[xmax,ymin],[xmax,ymax],[xmin,ymax]].map(([x,y])=>ego(x,y)));
    ctx.closePath();ctx.fillStyle='#59ebc035';ctx.fill();ctx.strokeStyle=colors.path;ctx.lineWidth=1.4;ctx.stroke();
    plotPath(ctx,[ego(5,0),ego(-3,-2.5),ego(-2,0),ego(-3,2.5)]);ctx.closePath();ctx.fillStyle=colors.ego;ctx.fill();
  }
  if(following)ctx.restore();
  ctx.strokeStyle=colors.text;ctx.lineWidth=1.3;ctx.fillStyle=colors.text;
  ctx.textAlign='left';ctx.fillText(following?'车头 ↑':'北 ↑',15,20);
  const bar=following?10:25;
  line(ctx,15,height-17,15+bar*scale,height-17);ctx.fillText(`${bar} m`,20+bar*scale,height-13);
}

function drawLocalLayer(ctx,local,xmin,ymin,px,py,scale) {
  const {cell_m:cell,columns}=local;
  const rect=index=>[px(ymin+(index%columns)*cell),py(xmin+(Math.floor(index/columns)+1)*cell),cell*scale+.2,cell*scale+.2];
  if(layer==='height'){
    for(const [index,cm] of local.height_cells_cm){
      const hue=210-183*Math.max(0,Math.min(1,(cm+10)/290));
      ctx.fillStyle=`hsl(${hue},77%,58%)`;ctx.fillRect(...rect(index));
    }
    return;
  }
  ctx.fillStyle='#293747';
  for(const [index] of local.height_cells_cm)ctx.fillRect(...rect(index));
  ctx.fillStyle='#305679';
  for(const index of local.ground_cells)ctx.fillRect(...rect(index));
  ctx.fillStyle='#bc814e';
  for(const index of local.blocked_cells)ctx.fillRect(...rect(index));
}

function selectCenterlines(bev) {
  const topology=bev?.topology;
  if(!topology)return [];
  const dx=(bev.x_m[1]-bev.x_m[0])/topology.size,dy=(bev.y_m[1]-bev.y_m[0])/topology.size;
  const cells=topology.nodes_xy_confidence.map(([x,y])=>[
    Math.floor((x-bev.x_m[0])/dx),Math.floor((y-bev.y_m[0])/dy)]);
  const key=(i,j,di,dj)=>`${i},${j},${di},${dj}`;
  const candidates=new Map(topology.edges.map((edge,index)=>{
    const [a,b,confidence]=edge,[i,j]=cells[a],[ii,jj]=cells[b];
    return [key(i,j,ii-i,jj-j),{i,j,di:ii-i,dj:jj-j,confidence,index}];
  }));
  for(const item of candidates.values()){
    const {i,j,di,dj,confidence}=item;
    const adjacent=[-1,1].map(offset=>candidates.get(key(i+offset*di,j+offset*dj,di,dj))?.confidence||0);
    item.score=.70*confidence+.15*(adjacent[0]+adjacent[1]);
  }
  return topology.edges.filter((_,index)=>{
    const [a,b]=topology.edges[index],[i,j]=cells[a],[ii,jj]=cells[b],di=ii-i,dj=jj-j;
    const item=candidates.get(key(i,j,di,dj));
    // Keep the strongest parallel ridge across the line instead of a band of near duplicates.
    return [-1,1].every(offset=>{
      const side=candidates.get(key(i-offset*dj,j+offset*di,di,dj));
      return !side||item.score>side.score||(item.score===side.score&&item.index<side.index);
    });
  });
}

function drawBEV(snapshot, centerlines) {
  const surface=canvasContext('bevPlot'); if(!surface) return;
  const {ctx,width,height}=surface;
  if(!snapshot){waiting(ctx,width,height,showExample?'等待区域样例':'等待同帧拓扑和规划');return;}
  const {size,x_m,y_m,vehicle_dimensions_m,local,topology}=snapshot.bev;
  const [xmin,xmax]=x_m,[ymin,ymax]=y_m;
  const scale=Math.min((width-60)/(ymax-ymin),(height-52)/(xmax-xmin));
  const left=(width-(ymax-ymin)*scale)/2+8;
  const top=(height-(xmax-xmin)*scale)/2-3;
  const px=y=>left+(y-ymin)*scale;
  const py=x=>top+(xmax-x)*scale;
  const dx=(xmax-xmin)/size,dy=(ymax-ymin)/size;
  ctx.save(); ctx.beginPath(); ctx.rect(px(ymin),py(xmax),(ymax-ymin)*scale,(xmax-xmin)*scale); ctx.clip();
  const signal=layer==='learned'?topology?.road_probability:layer==='lidar'?snapshot.bev.lidar:null;
  if(signal){
    for(let i=0;i<size;i++) for(let j=0;j<size;j++){
      const v=signal[i*size+j]/255;
      if(v<(layer==='learned'?topology.thresholds.road:.02))continue;
      ctx.fillStyle=layer==='learned'?'#484069':`rgba(99,170,252,${Math.pow(v,.82)*.9})`;
      ctx.fillRect(px(ymin+j*dy),py(xmin+(i+1)*dx),dy*scale+.3,dx*scale+.3);
    }
  }else if(local&&(layer==='topology'||layer==='height')){
    drawLocalLayer(ctx,local,xmin,ymin,px,py,scale);
  }
  ctx.lineWidth=1; ctx.strokeStyle=colors.grid;
  for(let x=-5;x<=25;x+=5) line(ctx,px(ymin),py(x),px(ymax),py(x));
  for(let y=-15;y<=15;y+=5) line(ctx,px(y),py(xmin),px(y),py(xmax));
  ctx.strokeStyle='#607486'; ctx.setLineDash([5,5]); line(ctx,px(0),py(xmin),px(0),py(xmax)); ctx.setLineDash([]);
  if(layer==='topology'&&local){
    const vertices=local.nodes_xyw_m.map(([x,y])=>[px(y),py(x)]);
    ctx.strokeStyle='#82b8ff';ctx.lineWidth=2;ctx.fillStyle='#c3deff';
    for(const [a,b] of local.edges)line(ctx,...vertices[a],...vertices[b]);
    for(const vertex of vertices){ctx.beginPath();ctx.arc(...vertex,2.5,0,2*Math.PI);ctx.fill();}
  }
  if(layer==='learned'&&topology){
    const vertices=topology.nodes_xy_confidence.map(([x,y])=>[px(y),py(x)]);
    ctx.strokeStyle='#d2b5ff';ctx.lineWidth=2.5;ctx.lineCap='round';
    for(const [a,b,confidence] of centerlines){
      ctx.globalAlpha=.60+.40*confidence;line(ctx,...vertices[a],...vertices[b]);
    }
    ctx.globalAlpha=1;
  }
  const [length,vehicleWidth]=vehicle_dimensions_m;
  ctx.fillStyle='#1c3043'; ctx.strokeStyle=colors.ego; ctx.lineWidth=1.7;
  ctx.fillRect(px(-vehicleWidth/2),py(length/2),scale*vehicleWidth,scale*length);
  ctx.strokeRect(px(-vehicleWidth/2),py(length/2),scale*vehicleWidth,scale*length);
  ctx.fillStyle=colors.ego; ctx.beginPath();ctx.moveTo(px(0),py(2));ctx.lineTo(px(-.47),py(.7));ctx.lineTo(px(.47),py(.7));ctx.fill();
  ctx.strokeStyle=colors.path; ctx.lineWidth=2.6; ctx.lineJoin='round';
  ctx.beginPath();ctx.moveTo(px(0),py(0));for(const [x,y] of snapshot.plan)ctx.lineTo(px(y),py(x));ctx.stroke();
  ctx.fillStyle=colors.path; ctx.textAlign='left';
  let lastLabel=null;
  snapshot.plan.forEach(([x,y],index)=>{
    const point=[px(y),py(x)];
    ctx.beginPath();ctx.arc(...point,index===snapshot.plan.length-1?4:3,0,2*Math.PI);ctx.fill();
    const spaced=!lastLabel||Math.hypot(point[0]-lastLabel[0],point[1]-lastLabel[1])>15;
    if(spaced||index===snapshot.plan.length-1){
      ctx.strokeStyle='#101923';ctx.lineWidth=3.5;
      const label=`${snapshot.horizon_s[index]} s`;ctx.strokeText(label,point[0]+7,point[1]-4);ctx.fillText(label,point[0]+7,point[1]-4);lastLabel=point;
    }
  });
  ctx.restore();
  ctx.strokeStyle='#50677c';ctx.lineWidth=1;ctx.strokeRect(px(ymin),py(xmax),(ymax-ymin)*scale,(xmax-xmin)*scale);
  ctx.fillStyle=colors.text;ctx.textAlign='right';
  for(let x=-5;x<=25;x+=5)ctx.fillText(String(x),px(ymin)-6,py(x)+4);
  ctx.textAlign='center';
  for(let y=-10;y<=10;y+=10)ctx.fillText(String(y),px(y),py(xmin)+15);
  ctx.fillText('横向 · 右为正 (m)',px(0),py(xmin)+26);
  ctx.fillText('前向 (m) ↑',px(0),py(xmax)-7);
}

function drawSpeed() {
  const surface=canvasContext('speedPlot');if(!surface)return;
  const {ctx,width,height}=surface;
  if(!data){waiting(ctx,width,height);return;}
  const values=data.plan.map(point=>point[2]*3.6), now=data.speed_mps*3.6;
  const peak=Math.max(5,Math.ceil(Math.max(now,...values)/5)*5);
  const left=43, right=width-18, top=15, bottom=height-31;
  const px=t=>left+t*(right-left)/4, py=v=>bottom-v*(bottom-top)/peak;
  ctx.fillStyle=colors.text;ctx.strokeStyle=colors.grid;ctx.lineWidth=1;
  ctx.textAlign='right';
  for(let v=0;v<=peak;v+=5){line(ctx,left,py(v),right,py(v));ctx.fillText(String(v),left-8,py(v)+4);}
  ctx.textAlign='center';
  for(let t=0;t<=4;t++){line(ctx,px(t),top,px(t),bottom);ctx.fillText(`${t} s`,px(t),bottom+18);}
  ctx.fillText('km/h',26,top-1);
  ctx.strokeStyle=colors.now;ctx.setLineDash([5,5]);line(ctx,left,py(now),right,py(now));ctx.setLineDash([]);
  ctx.strokeStyle=colors.path;ctx.lineWidth=2.5;ctx.beginPath();
  values.forEach((v,i)=>{const x=px(data.horizon_s[i]),y=py(v);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});ctx.stroke();
  ctx.fillStyle=colors.path;values.forEach((v,i)=>{ctx.beginPath();ctx.arc(px(data.horizon_s[i]),py(v),3,0,2*Math.PI);ctx.fill();});
}

function table(id, rows, span) {
  const body=byId(id);body.replaceChildren();
  for(const row of rows){
    const tr=body.insertRow();
    for(const text of row){const td=tr.insertCell();td.textContent=text;if(row.length===1)td.colSpan=span;}
  }
}

function renderMaps() {
  const snapshot=showExample?example:data;
  const local=snapshot?.bev?.local;
  const learned=snapshot?.bev?.topology;
  const centerlines=layer==='learned'?selectCenterlines(snapshot?.bev):[];
  byId('liveMaps').setAttribute('aria-pressed',String(!showExample));
  byId('exampleMaps').setAttribute('aria-pressed',String(showExample));
  byId('exampleMaps').disabled=!example;
  byId('mapMode').textContent=snapshot
    ? `${showExample?'区域样例':'实时'} · 仿真 ${metric(snapshot.sim_s,'s')} · 已行驶 ${metric(snapshot.traveled_m,'m')}`
    : showExample?'等待区域样例':'等待实跑观测';
  byId('routeStatus').textContent=network
    ? `${followRoad?(snapshot?.navigation?'随车 84 × 84 m · 车头朝上':'等待自车位置 · 全程预览'):'全程 · 北向上'} · ${roadLayer==='osmMap'?network.format:scene?.format||'OpenDRIVE'}`
    : '正在读取道路网络。';
  byId('frame').textContent=snapshot?`观测帧 ${snapshot.observation_frame} · 自车坐标 36 × 32 m`:'帧 —';
  byId('layerSwatch').className=`swatch ${layer}`;
  byId('layerLabel').textContent=layerLabels[layer];
  byId('blockedLegend').hidden=layer!=='topology';
  byId('roadLegend').hidden=layer!=='learned';
  const graphStatus=local?.ground_estimated
    ? `${local.nodes_xyw_m.length} 个节点 · ${local.edges.length} 条连接 · 依据单帧 LiDAR 地面拟合，空白表示未观测。`
    : '地面回波不足，当前观测无法重建连通图。';
  const learnedStatus=learned
    ? `显示 ${centerlines.length} 条主要连接 · JSON 包含全部 ${learned.edges.length} 条候选 · 相机、LiDAR 和短时里程计`
    : '本帧没有模型拓扑输出，可查看 LiDAR 连通或启动新一趟。';
  const localStatuses={learned:learnedStatus,topology:graphStatus,height:'0.5 m 网格 · 颜色为格内最高回波相对车体的高度。',
    lidar:'32 × 32 网格 · 模型输入中的 LiDAR 回波。'};
  byId('localStatus').textContent=snapshot?localStatuses[layer]:'等待同帧拓扑和规划。';
  const download=byId('mapDownload');
  download.hidden=!snapshot;
  download.href=showExample?`/api/map-example?run=${encodeURIComponent(example?.run_id||'')}`:'/api/diagnostics';
  table('waypoints',snapshot?snapshot.plan.map(([x,y,v],index)=>[`${snapshot.horizon_s[index]} s`,x.toFixed(2),y.toFixed(2),(v*3.6).toFixed(1)]):[['等待模型输出']],4);
  drawNavigation(snapshot);drawBEV(snapshot,centerlines);
}

function renderDiagnostics() {
  byId('inference').textContent=metric(data?.inference_ms,'ms');
  byId('age').textContent=metric(data?.observation_age_ms,'ms',0);
  if(data){
    const percent=v=>`${(100*v).toFixed(1)}%`;
    table('controls',['steer','throttle','brake'].map((name,index)=>[
      ['转向','油门','制动'][index],percent(data.auxiliary[index]),percent(data.applied[name])]),3);
  }else{
    table('controls',[['等待模型输出']],3);
  }
  renderMaps();drawSpeed();
}

function renderButtons() {
  byId('run').disabled=!connected||sendingCommand||!!state.running;
  byId('stop').disabled=!connected||sendingCommand||!state.running||state.phase==='stopping';
}

function render(value){
  const changed=state.run_id!==value.run_id;
  if(changed){
    data=null;imageKey='';nextExampleAt=0;
    if(!pinnedRun)example=null;
    renderDiagnostics();
  }
  state=value;
  byId('phase').textContent=labels[value.phase]||'连接中';byId('phase').dataset.phase=value.phase||'';
  renderButtons();byId('run').textContent=value.run_id?'再跑一趟':'开始驾驶';
  byId('speed').textContent=metric(value.speed_kmh,'km/h');byId('distance').textContent=metric(value.traveled_m,'m');
  byId('remaining').textContent=metric(value.goal_distance_m,'m');byId('clock').textContent=metric(value.sim_s,'s');
  byId('cue').textContent=maneuvers[value.maneuver]||'等待导航指令';
  byId('source').textContent='控制来源 '+(sources[value.control_source]||'—');
  byId('note').textContent=value.running?'相机和模型诊断随仿真更新。':value.run_id?'已保留本次最后一帧和规划。可以点击「再跑一趟」。':'点击「开始驾驶」运行一趟配送。';
  if(changed||!value.views?.includes(view)){
    byId('picture').hidden=true;byId('placeholder').hidden=false;
    byId('placeholder').textContent=value.running?'正在等待相机画面':'等待开始驾驶';
  }
}

async function poll(){
  try{
    const status=await fetch('/api/state',{signal:AbortSignal.timeout(3000)});
    if(!status.ok)throw new Error();
    const current=await status.json();
    connected=true;render(current);
    byId('connectionStatus').hidden=true;
  }catch(_){
    connected=false;renderButtons();
    byId('phase').textContent='连接中断';
    byId('connectionStatus').hidden=false;
    byId('note').textContent='正在尝试重新连接 Docker 查看器。';
  }
  if(connected)await pollMapData();
  setTimeout(poll,150);
}

async function pollMapData(){
  try{
    const diagnostics=await fetch('/api/diagnostics',{signal:AbortSignal.timeout(3000)});
    if(diagnostics.ok){
      const next=await diagnostics.json();
      if(next.run_id===state.run_id&&next.bev&&(!data||next.observation_frame!==data.observation_frame)){
        data=next;renderDiagnostics();
      }
    }
    if((state.run_id||pinnedRun)&&Date.now()>=nextExampleAt&&(!example||(!pinnedRun&&state.running))){
      nextExampleAt=Date.now()+1200;
      const response=await fetch(`/api/map-example${pinnedRun?`?run=${encodeURIComponent(pinnedRun)}`:''}`,{signal:AbortSignal.timeout(3000)});
      if(response.ok){
        const next=await response.json();
        if(next.run_id===(pinnedRun||state.run_id)&&next.bev?.local&&next.observation_frame!==example?.observation_frame){
          example=next;renderMaps();
        }
      }
    }
  }catch(_){}
}

function frames(){
  const key=`${state.run_id}/${view}/${state.running}`;
  if(!pending&&state.views?.includes(view)&&(state.running||key!==imageKey)){
    pending=true;const requestedView=view,requestedRun=state.run_id,img=new Image();
    img.onload=()=>{
      pending=false;if(requestedView!==view||requestedRun!==state.run_id)return;
      imageKey=key;img.id='picture';img.alt='Town15 车辆实时相机画面';byId('picture').replaceWith(img);byId('placeholder').hidden=true;
    };
    img.onerror=()=>{pending=false;};img.src=`/frame/${view}?v=${++counter}`;
  }
  setTimeout(frames,65);
}

function switchButtons(ids,select){
  for(const id of ids)byId(id).addEventListener('click',()=>{
    for(const item of ids)byId(item).setAttribute('aria-pressed',String(item===id));select(id);
  });
}

switchButtons(['chase','front'],id=>{view=id;imageKey='';render(state);});
switchButtons(['learned','topology','height','lidar'],id=>{layer=id;renderMaps();});
switchButtons(['osmMap','sceneMap'],id=>{roadLayer=id;renderMaps();});
switchButtons(['followMap','wholeMap'],id=>{followRoad=id==='followMap';renderMaps();});
switchButtons(['liveMaps','exampleMaps'],id=>{showExample=id==='exampleMaps';renderMaps();});

async function loadRoads(){
  try{
    const [osm,opendrive]=await Promise.all([fetch('/api/network'),fetch('/api/scene-network')]);
    if(osm.ok)network=await osm.json();
    if(opendrive.ok)scene=await opendrive.json();
    renderMaps();
    if(network&&scene)return;
  }catch(_){}
  byId('routeStatus').textContent='道路网络尚未加载。';
  setTimeout(loadRoads,2500);
}
async function command(name){
  if(sendingCommand)return;
  sendingCommand=true;renderButtons();
  const notice=byId('commandStatus');
  notice.hidden=true;
  try{
    const result=await fetch(`/api/${name}`,{method:'POST',headers:{'X-Optimus-Viewer':'1'}});
    if(!result.ok&&result.status!==409){
      const payload=await result.json().catch(()=>({}));
      throw new Error(payload.error||`HTTP ${result.status}`);
    }
    if(name==='start'){showExample=false;renderMaps();}
  }catch(error){
    notice.textContent=`${name==='start'?'启动驾驶':'停止驾驶'}失败（${error.message}）。`;
    notice.hidden=false;
  }finally{
    sendingCommand=false;renderButtons();
  }
}
byId('run').addEventListener('click',()=>command('start'));
byId('stop').addEventListener('click',()=>command('stop'));
const resize=new ResizeObserver(()=>{renderMaps();drawSpeed();});
for(const id of ['routePlot','bevPlot','speedPlot'])resize.observe(byId(id));
if(location.protocol==='http:'||location.protocol==='https:'){
  byId('fileNotice').hidden=true;
  byId('viewerApp').hidden=false;
  renderDiagnostics();loadRoads();poll();frames();
  if(location.hash==='#maps')byId('maps').scrollIntoView();
}
