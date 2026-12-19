'use strict';
const previousReview=window.CameraReview;
const sensorKeys=['front','left','right','rear'];
const sceneNames=['前视','左视','右视','后视'];
const signed=v=>v.toFixed(2)+'°';
window.CameraReview={...previousReview,
 arms:['base','query','context','guarded'],focus:'guarded',shortName:'几何保护',
 patchModels:['context','guarded'],
 method:{base:'原版',query:'高分辨率查询',context:'上轮共享版',guarded:'本轮几何保护',without_read:'本轮关读取',
  odometry:'仅里程计对齐',slam:'特征地图对齐',slip:'里程计有偏差',relocated:'有偏差再对齐',past_off:'上轮关读取',reference_rig:'录制参数',drifted:'持续偏航误差',aligned:'单帧配准',submap:'子图配准',clean:'录制参数再配准'},
 colors:{base:'#ffc079',query:'#79baff',context:'#d8a1ff',guarded:'#48e4cd',without_read:'#efb0bd',
  odometry:'#ffc079',slam:'#48e4cd',slip:'#d8a1ff',relocated:'#79baff',past_off:'#ffc079',reference_rig:'#8ccfff',drifted:'#ffbc70',aligned:'#d8a1ff',submap:'#48e4cd',clean:'#95e2f2'},
 activeCase:null,edgeKey:0,subIds:{},
 initial(){return 'dev-308'},
 field(){return $('field').value},
 displayed(k){
  if(mode==='direct')return k;
  if($('scenario').value==='mapping')return ['odometry','slam','slip','relocated'][arms.indexOf(k)];
  if($('scenario').value==='lost')return ['past_off','context','without_read','guarded'][arms.indexOf(k)];
  if($('scenario').value==='registration')return ['reference_rig','drifted','aligned','submap'][arms.indexOf(k)];
  return k==='query'&&$('versus').value==='without_read'?'without_read':k
 },
 current(k){
  if(mode==='direct')return graphs[k]?.[at]?.direct;
  const row=graphs.guarded?.[at];
  if($('scenario').value==='mapping'){
   if(k==='guarded')return row?.[$('versus').value==='slip'?'relocated':'slam'];
   return k==='odometry'?row?.fused:row?.[k]
  }
  if(k==='past_off')return graphs.context?.[at]?.without_read;
  if(k==='reference_rig')return row?.fused;
  if(['aligned','submap','drifted','clean','without_read'].includes(k))return row?.[k];
  if(k==='guarded'&&$('scenario').value==='registration')return row?.submap;
  return graphs[k]?.[at]?.fused
 },
 sync(){this.dashboard();this.perFrame()},
 mode(){
  const direct=mode==='direct';
  if(direct){$('scenario').value='compare';this.configure()}
  $('scenario').disabled=direct;
  $('field').disabled=$('heat').disabled=$('viewpoint').disabled=direct;
  if($('patches').hidden)$('field').disabled=$('heat').disabled=$('viewpoint').disabled=true;
  if(direct&&$('versus').value==='without_read')$('versus').value='context'
 },
 prepare(){
  previousReview.prepare.call(this);
  for(const key of ['scenario','field','sensor','bias','bank'])setSelect(key,Q.get(key));
  for(const key of ['sensor','bias','bank','coarse','refined'])$(key).onchange=()=>this.overlay();
  $('align').ontoggle=()=>this.overlay();
  if(location.hash==='#align'||Q.get('show')==='align')$('align').open=true;
  for(const [k,pos] of [['betterPose','up'],['worsePose','down']])$(k).onclick=()=>{
   const arm=$('versus').value==='slip'?'relocated':'slam';
   const id=arm+'_'+$('span').value+'_'+pos,group=state.paired?.windows?.[id]||[];
   if(!group.length){$('poseError').textContent='暂无该条件的记录。';return}
   const pointer=idx[id]||0;idx[id]=pointer+1;
   this.poseWindow=group[pointer%group.length];this.poseVariant=arm;
   const [,t,i]=this.poseWindow;change(t,i).catch(fault)
  };
  setSelect('span',Q.get('span'));
  $('span').onchange=()=>{this.poseWindow=null;this.perFrame()};
  $('field').onchange=()=>{$('heat').checked=true;describe()};
  $('scenario').onchange=()=>{pause();this.configure();if($('scenario').value==='lost')this.goLoss(+$('caseIndex').value);else{this.dashboard();describe()}};
  $('caseIndex').onchange=e=>this.goLoss(+e.target.value);
  $('prevLoss').onclick=()=>this.goLoss(+$('caseIndex').value-1);
  $('nextLoss').onclick=()=>this.goLoss(+$('caseIndex').value+1);
  for(const [id,list] of Object.entries({rare:'sparse',effective:'corrected',worse:'regression',false:'clean_change',rescue:'rescued'})){
   $(id).onclick=()=>{
    const found=(list==='rescued'?state.combined:state.density)?.cases[list];
    if(!found?.length)return;
    const a=this.subIds[list]||0,[t,n,v,frame,trial]=found[a%found.length];this.subIds[list]=a+1;
    $('sensor').value=v;$('bias').value=trial??(id==='false'?0:1);$('bank').value=id==='rescue'?'combined':'readings';
    change(t,n).catch(fault)
   }
  }
  this.configure()
 },
 copy(params){
  previousReview.copy.call(this,params);
  for(const key of ['scenario','field','sensor','bias','bank'])params.set(key,$(key).value);
  if($('scenario').value==='mapping')params.set('span',$('span').value);
  if($('align').open)params.set('show','align');
  if($('scenario').value==='lost')params.set('record',$('caseIndex').value)
 },
 configure(){
  const type=$('scenario').value;
  $('focusLane').hidden=type!=='lost';
  $('increments').hidden=type!=='mapping';
  $('patches').hidden=type==='mapping'||type==='registration';
  for(const field of ['heat','viewpoint','field'])$(field).disabled=mode==='direct'||$('patches').hidden;
  let opts=type==='mapping'?['odometry','slip']:type==='lost'?['context','without_read','past_off']:type==='registration'?['drifted','aligned','reference_rig']:['context','base','query','without_read'];
  const sel=$('versus'),old=sel.value;
  sel.replaceChildren(...opts.map(k=>new Option('对照'+method[k],k)));
  if(type==='compare')setSelect('versus',old);
  if(!clip)setSelect('versus',Q.get('versus'));
  if(mode==='direct')sel.options[3].disabled=true
 },
 goLoss(n){
  const losses=state.previous.losses,id=(n+losses.length)%losses.length,v=losses[id];
  $('caseIndex').value=id;this.activeCase=v;
  $('scenario').value='lost';this.configure();
  change(v.tag,v.index).catch(fault)
 },
 example(up){
  if($('scenario').value==='mapping'){
   const key='map_'+($('versus').value==='slip'?'slip':'guarded')+'_'+$('by').value+'_'+(up?'up':'down'),rows=state.paired.cases[key];
   if(rows?.length){const n=idx[key]||0;idx[key]=(n+1)%rows.length;change(rows[n][1],rows[n][2]).catch(fault)}
   else $('note').textContent='没有符合条件的帧';
   return true
  }
  if($('scenario').value!=='registration')return false;
  const key='align_'+$('versus').value+'_'+$('by').value+'_'+(up?'up':'down'),rows=state.paired.cases[key];
  if(rows?.length){const n=idx[key]||0;idx[key]=(n+1)%rows.length;change(rows[n][1],rows[n][2]).catch(fault)}
  else $('note').textContent='没有符合条件的帧';
  return true
 },
 highlight(ctx,project){
  if($('scenario').value!=='lost'||!this.activeCase)return;
  const current=this.activeCase;
  if(current.tag!==tag||current.index!==at)return;
  ctx.save();ctx.strokeStyle='#ffcf5b';ctx.lineWidth=8;ctx.setLineDash([16,7]);
  for(const q of current.lost){
   const path=clip[at].truth.p[q.ref];ctx.beginPath();
   for(const [x,y] of path)ctx.lineTo(...project(x/100,y/100));
   ctx.stroke()
  }
  ctx.restore()
 },
 drawFeature(){
  const row=graphs.guarded?.[at]?.feature,s=row?.slam,control=$('versus').value==='slip';
  const selected=control?'relocated':'slam';
  $('sub').textContent=$('by').selectedOptions[0].textContent+' · '+method[$('versus').value]+' → '+method[selected];
  $('note').textContent='左侧两组对照正常里程计，右侧两组每 8 帧向地图位移加入交替偏差。相机和 LiDAR 未改变。下图展示正常里程计的特征更新。';
  $('poseFrame').textContent='帧 '+clip[at].frame;
  $('betterPose').disabled=$('worsePose').disabled=!state.paired;
  const layer=s?atob(s.layer):'';
  ['priorMap','writeMap','deltaMap'].forEach((name,i)=>{
   const c=$(name),ctx=c.getContext('2d');ctx.fillStyle='#091622';ctx.fillRect(0,0,512,576);
   c.dataset.frame=clip[at].frame;
   if(!s)return;
   ctx.save();ctx.fillStyle=['#65b3ff','#ffba62','#53f7cf'][i];
   for(let k=0;k<1024;k++){
    const v=layer.charCodeAt(i*1024+k);
    if(!v)continue;
    ctx.globalAlpha=Math.sqrt(v/255);ctx.fillRect((k%32)*16,(31-(k>>5))*18,15,17)
   }
   ctx.restore();
   ctx.strokeStyle='#b9dcf544';ctx.lineWidth=1;ctx.setLineDash([]);
   for(let z=0;z<=8;z++){ctx.beginPath();ctx.moveTo(64*z,0);ctx.lineTo(64*z,576);ctx.stroke()}
   for(let z=0;z<=9;z++){ctx.beginPath();ctx.moveTo(0,64*z);ctx.lineTo(512,64*z);ctx.stroke()}
   if($('van').checked)MetisVan.draw(ctx,([x,y])=>[256+y*16,448-x*16,1])
  });
  $('poseDecision').textContent=!s?'等待本段评测':s.used?'采用特征对齐':'保留里程计';
  const registration=t=>t.n?'拟合 '+t.n+' 格，独立核验 '+t.check+' 格。前向 '+(100*t.change[0]).toFixed(1)+' cm，右向 '+(100*t.change[1]).toFixed(1)+' cm，偏航 '+signed(t.change[2])+'。':'本帧未启动位姿修正，按里程计对齐后继续读取和写入。';
  $('poseDetails').textContent=s?registration(s):'';
  if(s&&control)$('poseDetails').textContent+='　偏差组 '+(row.relocated.bias?'本帧注入偏差。':'本帧未注入偏差。')+registration(row.relocated);
  $('novel').textContent=s?'本帧写入 '+(s.fresh+s.seen)+' 格，其中 '+s.fresh+' 格为新覆盖，'+s.seen+' 格更新已有观测。写入权重大于 0.05，历史支持低于 0.15 视为新覆盖。':'';
  const windowId=selected+'_'+$('span').value+'_';
  const w=this.poseVariant===selected&&this.poseWindow?.[1]===tag&&this.poseWindow[2]===at?this.poseWindow:
   ['up','down'].flatMap(k=>state.paired?.windows[windowId+k]||[]).find(x=>x[1]===tag&&x[2]===at);
  $('poseError').textContent=w?method[selected]+' · '+$('span').value+' 秒，起始帧 '+clip[w[4]].frame+'，末帧 '+w[3]+'。位置误差 '+(100*w[5]).toFixed(1)+' → '+(100*w[6]).toFixed(1)+' cm。':''
 },
 perFrame(){
  if(!clip)return;
  this.patch();
  const current=clip[at].frame;
  $('trace').textContent='帧 '+current+'　·　灰色沿用输入';
  if($('scenario').value==='lost'){
   const records=state.previous.losses;
   let selected=+$('caseIndex').value;
   if(records[selected]?.tag!==tag||records[selected].index!==at)selected=records.findIndex(e=>e.tag===tag&&e.index===at);
   const e=records[selected];this.activeCase=e;
   if(e){
    $('caseIndex').value=selected;
    const detail=e.lost.map(l=>(l.role==='up'?'上游':'下游')+' #'+l.slot+'　'+l.before.toFixed(3)+' m → '+(l.after==null?'未发布':l.after.toFixed(3)+' m')).join('　');
    $('why').textContent=detail+'　·　'+(e.retained?'原始连边仍存在':'原查询对不再发布')+(e.recovered==null?'':e.recovered?'　·　本轮找回':'　·　本轮未找回')
   }else $('why').textContent='当前帧不在原 90 条记录内，可用左右按钮跳转'
  }
  const q=+$('condition').value;
  const text=(k,v)=>{
   const r=graphs[k]?.[at];if(!r)return '—';
   return '<span '+(r.active[q][v]?style(k):'class="muted"')+'>'+r.yaw[q][v].toFixed(3)+'</span>'
  };
  $('yawTable').innerHTML=table(['视角','参考 °','输入 °','上轮历史建议 °','本轮历史建议 °'],sceneNames.map((s,i)=>{
   const r=[0,-90,90,180][i];
   return [s,r,r+(q?[1,-1,1,-1][i]:0),text('context',i),text('guarded',i)]
  }));
  const writing=$('field').value==='writing';
  $('hotLabel').textContent=writing?'本轮写入 0 → 1':'历史读取 0 → 1';
  document.querySelector('.heatbar').style.background=writing?'linear-gradient(90deg,#14202c,#ffc05e)':'';
  if($('scenario').value==='registration'){
   $('sub').textContent=$('by').selectedOptions[0].textContent+' · '+method[$('versus').value]+' → 子图配准';
   $('note').textContent='同一权重，独立历史。仅改变相机偏航参数，重建核心与外围投影后再融合。偏差按前、左、右、后分别为 +1°、−1°、+1°、−1°。'
  }
  if($('scenario').value==='mapping')this.drawFeature();
  this.overlay();
  if(!this.located&&['#patches','#align','#increments'].includes(location.hash)&&tab==='replay'){
   this.located=true;requestAnimationFrame(()=>$(location.hash.slice(1)).scrollIntoView({block:'center'}))
  }
 },
 async overlay(){
  const ticket=++this.edgeKey;
  if(!$('align').open||!clip||!graphs.control)return;
  const i=+$('sensor').value,j=+$('bias').value,combined=$('bank').value==='combined',key=sensorKeys[i];
  const row=graphs.control[at],readings=row[$('bank').value][j],r=readings[i],s=row.stats;
  const angle=k=>[0,-90,90,180][k]+[0,1,-1][j]*[1,-1,1,-1][k];
  $('opticalFrame').textContent=sceneNames[i]+'　·　帧 '+row.frame;
  $('yawChange').textContent=signed(angle(i))+' → '+signed(angle(i)+r.delta)+(r.delta?'　已修正':'　沿用输入');
  $('support').textContent='本帧有效边缘 '+row.readings[j][i].n+' 个，子图合计 '+row.combined[j][i].n+' 个。当前方案有 '+r.votes+' / 3 个分区剔除测试支持候选，积累权重 '+r.weight.toFixed(1)+'。';
  $('basis').textContent='历史 '+s.past+' 帧 · 当前 '+fmt(s.raw)+' 个体素 · 子图 '+fmt(s.map_voxels)+' 个体素。'+(s.ok?'验证点距离 '+(100*s.prior).toFixed(1)+' → '+(100*s.residual).toFixed(1)+' cm，'+(s.refined?'采用 ICP 修正。':'沿用里程计。'):'历史不可用或配准未通过。');
  $('orientation').innerHTML=table(['相机','初始偏航 °','当前边缘','叠加后边缘','单帧方案 °','子图方案 °'],sceneNames.map((s,k)=>[s,angle(k),row.readings[j][k].n,row.combined[j][k].n,(angle(k)+row.readings[j][k].delta).toFixed(2),(angle(k)+row.combined[j][k].delta).toFixed(2)]));
  const c=$('rawEdge'),ctx=c.getContext('2d');
  ctx.drawImage($('cam-'+key),0,0,960,540);
  try{
   const data=await urlJson('/edges/'+tag+'/'+at+'/'+key+'.json');
   if(ticket!==this.edgeKey||data.frame!==row.frame)return;
   const points=data.points[j].filter(p=>combined||!p[7]);
   if(points.length!==r.n)$('basis').textContent+='　历史点按厘米存储，视野边缘取整后显示 '+points.length+' 个。';
   for(const [x,y,u,v,z,a,b,old] of points){
    const px=combined?a:u,py=combined?b:v;
    if($('coarse').checked){ctx.lineWidth=2;ctx.strokeStyle='#ffb24a';ctx.beginPath();ctx.arc(x*2,y*2,5,0,2*Math.PI);ctx.stroke()}
    if($('refined').checked){ctx.fillStyle=old?'#e192ff':'#29f8dc';ctx.beginPath();ctx.arc(px*2,py*2,3,0,2*Math.PI);ctx.fill()}
   }
   c.dataset.frame=data.frame;c.dataset.n=points.length
  }catch(e){if(ticket===this.edgeKey)$('basis').textContent='边缘图加载失败 · '+e.message}
 },
 dashboard(){
  previousReview.dashboard.call(this);
  if(tab==='training'){
   const l=state.arms.guarded.live,u=state.device;
   const next=u?.next?'　·　下次 GPU 检查 '+new Date(u.next*1000).toLocaleTimeString():'';
   $('badge').textContent='整模上限 '+(l.limit||'—')+' 轮　·　完成 '+(l.completed||0)+' 轮';
   $('clock').textContent='当前轮 '+fmt(l.frames)+' / '+fmt(l.total||444877)+' 帧　·　最佳轮 '+(l.best??'待完整验证')+'　·　连续未提升 '+(l.stale||0)+' / 8 轮'+next;
   const nodes=$('trio').querySelectorAll('.big');
   nodes.forEach((e,i)=>{const v=state.arms[arms[i]].live;if(v.limit&&e.nextSibling?.nodeType===3)e.nextSibling.nodeValue=' 步　·　第 '+Math.min(v.epoch,v.limit)+' / '+v.limit+' 轮'})
  }
  if(tab==='replay'){
   $('title').textContent='车道几何与点云配准';
   const rows=state.previous.losses,sel=$('caseIndex');
   if(!sel.options.length){
    rows.forEach((v,i)=>sel.add(new Option((i+1)+' / '+rows.length+'　'+v.tag+'　帧 '+v.frame+'　'+v.edge.join('→'),i)));
    setSelect('caseIndex',Q.get('record'))
   }
   const p=state.paired;
   if(p?.recovered)rows.forEach((v,i)=>v.recovered=p.recovered[i]);
   if($('scenario').value!=='compare'){
    $('bench').hidden=true;
    $('title').textContent=$('scenario').value==='lost'?'90 条失配连接 · 黄色为失配参考车道':$('scenario').value==='mapping'?'BEV 特征地图 · 定位与更新':'固定标定偏差 · 按同帧对照'
   }
  }
 },
 results(p){
  const info=state.previous;
  const headers=['模型','车道 F1','半米命中','正确连接','连接召回','已知误接','重复车道'];
  const pack=(k,m)=>[method[k]||k,pct(m.f1),fmt(m.half),fmt(m.true_edges)+' / '+fmt(m.target_edges),pct(m.successor_recall),fmt(m.fp_known),fmt(m.repeated)];
  let h='';
  if(!p){
   h=box('开发集核验','<p>43 段按时间顺序推理。原版、查询版和上轮共享版可先回放。本轮按片段开放，全部配对后发布统计。</p>');
   $('caseList').innerHTML=table(['片段',...arms.map(k=>method[k])],state.clips.map(e=>[e.tag,...arms.map(k=>state.arms[k].done[e.tag]||'—')]))
  }else{
   h+=box('固定第 55,040 步 · 9,598 帧',table(headers,arms.map(k=>pack(k,p.summary[k].fused))));
   const t=p.summary.guarded;
   h+=box('局部 BEV 特征建图 · 使用同一权重',table(headers,[pack('odometry',t.fused),...['slam','slip','relocated'].map(k=>pack(k,t[k]))])+
    '<p>只修正局部记忆的平面位姿，保留传感器输入、原有双帧编码器和上游里程计。偏差实验每 8 帧将地图对齐的前向、右向和偏航增量分别改变 16 cm、32 cm 和 0.65°，符号交替。</p>');
   h+=box('按独立车体位姿评估局部漂移',table(['对照','间隔','有效窗口','平均位置误差 cm','平均偏航误差 °'],['guarded','slam','slip','relocated'].flatMap(k=>[1,5].map(n=>{
    const d=p.drift[k+'_'+n];
    return [method[k==='guarded'?'odometry':k],n+' 秒',fmt(d.samples),(100*d.meters/d.samples).toFixed(2),(d.deg/d.samples).toFixed(4)]
   })))+'<p>记录位姿仅供离线核验。所有时间窗均从相同起点独立对齐。正常输入采用 '+fmt(p.motion.slam_ordinary.used)+' 次修正。</p>');
   if(p.drift?.translation_5){
    const group=(k,id)=>p.drift[k+'_'+id];
    h+=box('偏差输入 · 分开检查平移与偏航',table(['统计范围','窗口','未修正 cm','仅平移 cm','仅偏航 cm','完整修正 cm'],[
     ['1','1 秒'],['5','5 秒'],['5_all_accepted','5 秒 · 每次注入均修正'],['5_skipped','5 秒 · 至少一次未修正'],
     ['5_opposite','5 秒 · 正负注入次数相同'],['5_unbalanced','5 秒 · 正负注入次数不同']
    ].map(([id,label])=>[label,fmt(group('slip',id).samples),...['slip','translation','rotation','relocated'].map(k=>{
     const x=group(k,id);return x.samples?(100*x.meters/x.samples).toFixed(2):'—'
    })]))+'<p>只对已保存的位姿修正逐项积分，未重新运行网络。偏差交替注入，部分时间窗内正负偏差会抵消。按是否漏修与正负次数分别分组，两种分组会重叠。</p>')
   }
   h+=box('相邻帧身份与一秒前地图投影',table(['模型','相邻帧均命中','换号','身份保持率','投影半米命中','投影正确连接','投影连接召回'],arms.map(k=>{
    const c=p.continuity[k],v=p.summary[k].projected;
    return [method[k],fmt(c.both),fmt(c.switches),pct(1-c.switches/c.both),fmt(v.half),fmt(v.true_edges),pct(v.successor_recall)]
   }))+'<p>仅将一秒前的输出按里程计投到本帧，未使用间隔内的观测。没有重跑连续遮挡或恢复过程。身份保持率只覆盖相邻帧均命中的车道。</p>');
   h+=box('本轮几何和记忆开关 · 同一权重',table(headers,[pack('仅当前实测',t.direct),pack('关闭新增读取',t.without_read),pack('固定写入权重',t.fixed_write),pack('启用读写',t.fused)])+
    '<p>关闭新增读取保留已有时序融合。固定写入权重使用同一历史影像和点云，关闭逐相机写入门控。当前实测仅使用当前传感器。</p>');
   h+=box('先对齐相机与点云，再做 BEV 融合',table(headers,[pack('录制参数',t.fused),...['clean','drifted','aligned','submap'].map(k=>pack(k,t[k]))])+
    '<p>使用同一份权重和原始图像，独立运行五份历史。持续偏差按前、左、右、后分别为 +1°、−1°、+1°、−1°。单帧和子图方案都可按时间积累配准得分。</p>');
   h+=box('有向连接变化 · 参考车道对',table(['本轮相对','新增','丢失','丢失时缺一端或两端','两端都有但丢失','净变化'],['base','query','context','without_read'].map(k=>{
    const d=p.causes[k+'Lost'],sum=o=>Object.values(o).reduce((x,y)=>x+y,0),lost=sum(d),win=sum(p.causes[k+'Gained']);
    return [method[k],win,lost,lost-(d.edgeMissing||0),d.edgeMissing||0,sign(win-lost)]
   })));
   h+=box('按录制分段抽样 5,000 次 · 95% 区间',table(['对照','半米命中率','连接召回','车道 F1'],Object.entries(p.ci).map(([k,v])=>[method[k]||k,...[v.half_rate,v.connection,v.lane].map(a=>a.join(' 至 '))]))+'<p>单位为百分点。前四行以本轮为准，配准相关行明确标出差值方向。</p>');
   $('caseList').innerHTML=table(['录制','帧数','参考连接',...arms.map(k=>method[k])],
    p.clips.map(e=>['<button data-tag="'+e.tag+'">'+e.tag+'</button>',e.base.frames,e.base.target_edges,...arms.map(k=>e[k].true_edges)]));
   document.querySelectorAll('[data-tag]').forEach(b=>b.onclick=()=>{switchTo('replay');change(b.dataset.tag).catch(fault)})
  }
  $('reviewTables').innerHTML=h;
  const attention=state.attention;
  const labels={normal:'正常输入',stale:'三路摘要均换早期帧',stale_keys:'仅换键',stale_values:'仅换值',self:'只读本路'};
  $('audit').innerHTML=box('上轮 90 条失配 · 18 段 72 帧'+(p?' · 本轮找回 '+p.recovered.filter(Boolean).length+' 条':''),
    (p?'<p>相同权重关闭读取找回 '+p.without.filter(Boolean).length+' 条，开关均找回 '+p.without.filter((v,i)=>v&&p.recovered[i]).length+' 条。上轮另外新增的 51 条，本轮保留 '+p.retained+' 条。整组相对关闭读取净增 '+p.changes.without_read_true_edges.net+' 条正确连接。</p>':'')+
    '<p>61 条原查询连接仍发布，29 条丢失一端查询。90 条连接共 91 个端点车道失配。几何距离按 12 个点平均计算。仅保存到厘米，阈值附近以原始匹配结果为准。</p>'+
    '<div style="max-height:360px" class="scroll">'+table(['逐条回放','片段','帧','参考连接','失配端','原查询对','本轮关读取','本轮开读取'],info.losses.map((e,i)=>[
     '<button data-edge="'+i+'">第 '+(i+1)+' 条</button>',e.tag,e.frame,e.edge.join(' → '),e.lost.map(x=>x.role==='up'?'上游':'下游').join('、'),e.retained?'仍发布':'缺失',p?(p.without[i]?'命中':'未命中'):'待核',p?(p.recovered[i]?'命中':'未命中'):'待核']))+'</div>')+
   box('四路相机同帧上下文 · 固定旧权重 · 192 帧',table(['其余三路输入','实测 F1','实测半米','实测正确连接','融合 F1','融合半米','融合正确连接'],Object.keys(labels).map(k=>[labels[k],...[attention.direct[k],attention.summary[k]].flatMap(m=>[pct(m.f1),m.half,m.true_edges])]))+
    '<p>8 段各取 24 帧。固定本路查询，另外三路的键或值取自此段窗口开始前约 1.2 秒的同一帧。这项检查只用于解释依赖，不改变训练。</p>');
  document.querySelectorAll('[data-edge]').forEach(b=>b.onclick=()=>{switchTo('replay');setMode('fused');this.goLoss(+b.dataset.edge);scrollTo(0,0)})
 },
 calibration(p){
  const b=state.combined,s=state.density;
  const name=x=>x.stop>1000?'≥ '+x.start:x.start+'–'+(x.stop-1);
  const f=x=>x.toFixed(4);
  let h=box('前置配准 · 每帧四路相机 · 38,392 个相机帧','<p>相同原始图像与点云，分别用无扰动、持续正向和持续反向 1° 测试。每个方向独立初始化。两个方向合计 76,784 次。按输入标定下可见的深度边缘候选数分组。</p>');
  h+=box('单帧点云 · 连续积累边缘得分',table(['有效边缘','有扰动样本','平均偏航误差 °','变好','变差','未改','无扰动误改率'],[...s.groups,s.all].map(x=>[x===s.all?'全部':name(x),fmt(x.trials),f(x.error),pct(x.better),pct(x.worse),pct(1-x.accepted),pct(x.changed)])));
  if(b){
   const t=b.totals;
   h+=box('局部子图与单帧点云 · 同一组相机帧',table(['输入边缘数','单帧候选均值','子图候选均值','单帧误差 °','子图误差 °','变好','变差','无扰动单帧 °','无扰动子图 °'],[...b.groups,b.all].map(x=>[x===b.all?'全部':name(x),x.single.toFixed(1),x.multi.toFixed(1),f(x.coarse),f(x.corrected),fmt(x.better),fmt(x.worse),f(x.false_single),f(x.false_multi)]))+
    '<p>最多使用过去 1 秒的 10 帧，按轮速和陀螺仪对齐。'+fmt(t.accepted)+' 帧通过静态结构检查，'+fmt(t.refined)+' 帧采用 ICP 修正。留出的配准点平均截断距离从 '+(100*t.before/t.accepted).toFixed(2)+' cm 变为 '+(100*t.after/t.accepted).toFixed(2)+' cm。这个距离只衡量局部一致性。</p>')
  }
  if(p){
   h+=box('固定偏差 · 仅前置配准与后续历史修正',table(['策略','输入误差 °','前置后 °','历史修正后 °','前视 °','左视 °','右视 °','后视 °'],Object.entries(p.projection).map(([k,v])=>[method[k],k==='clean'?0:1,f(v.input),f(v.final),...v.cameras.map(f)]))+'<p>点云几何估计在图像与 BEV 融合之前应用。历史修正只影响局部地图读取，结果不回写车架。</p>');
   h+=box('相同历史 · 只改变当前帧标定',table(['模型','输入','偏航误差 °','俯仰误差 °','位置误差 cm','视场误差 °'],['context','guarded'].flatMap(k=>['nominal','yaw','mount'].map((name,i)=>{
    const v=p.calibration[k][name];return [method[k],['无扰动','偏航 ±1°','综合扰动'][i],...[v.yaw_deg,v.pitch_deg,v.position_cm,v.fov_deg].map(f)]
   }))))
  }
  $('calTables').innerHTML=h
 }
};
