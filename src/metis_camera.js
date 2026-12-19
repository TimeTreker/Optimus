'use strict';
// Extend the existing synchronous four-camera player with the two map-read experiments.
window.CameraReview={
 arms:['base','query','camera','context'],
 focus:'context',
 method:{base:'原版',query:'高分辨率查询',camera:'独立相机＋地图',context:'共享上下文＋地图',without_read:'共享版关读取'},
 colors:{base:'#ffc079',query:'#79baff',camera:'#d8a1ff',context:'#48e4cd',without_read:'#efb0bd'},
 fields:['reference','lane','join','unknown','miss','heat','van'],
 current(k){return k==='without_read'?graphs.context?.[at]?.without_read:graphs[k]?.[at]?.[mode]},
 displayed(k){return k==='camera'&&$('versus').value==='without_read'&&mode==='fused'?'without_read':k},
 groundCell:560,
 connect(){
  for(const k of this.patchModels||['camera','context']){
   const c=$('map-'+k);
   let down=null;
   c.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY]});
   c.addEventListener('pointerup',e=>{
    if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>5||mode!=='fused'||this.displayed(k)!==k)return;
    const r=c.getBoundingClientRect();
    const x=view.y+(.5-(e.clientY-r.top)/r.height)*36/view.z;
    const y=view.x+((e.clientX-r.left)/r.width-.5)*32/view.z;
    const bin=x=>Math.min(31,Math.max(0,Math.floor(x)));
    this.groundCell=bin((x+8)*32/36)*32+bin(y+16);
    $('patchArm').value=k;$('patches').open=true;
    this.patch();paint()
   })
  }
 },
 patch(){
  if(!$('patches').open||!clip)return;
  const k=$('patchArm').value,row=graphs[k]?.[at],cell=this.groundCell;
  const c=$('patchImage'),ctx=c.getContext('2d'),w=c.width,h=c.height;
  ctx.fillStyle='#091622';ctx.fillRect(0,0,w,h);
  $('neighbors').replaceChildren();
  $('patchCam').textContent='';
  $('cell').textContent='前向 '+(-8+((cell>>5)+.5)*36/32).toFixed(2)+' m　右向 '+(cell%32-15.5).toFixed(2)+' m';
  if(mode!=='fused'||!row?.trace||this.displayed(k)!==k){
   $('reading').textContent=!row?.trace?'等待本段的评测输出。':'当前图层未使用新增历史读取。';return
  }
  const raw=atob(row.trace),mass=atob(row.mass);
  const entry=i=>Array.from({length:11},(_,j)=>raw.charCodeAt((i*1024+cell)*11+j));
  const level=i=>mass.charCodeAt(i*1024+cell);
  const rank=i=>level(i)+(entry(i)[9]<255?2:entry(i)[10]===0?1:0);
  const v=$('viewpoint').value;
  const id=v==='all'?[0,1,2,3].sort((a,b)=>rank(b)-rank(a))[0]:Number(v);
  const name=['front','left','right','rear'][id],trace=entry(id);
  const valid=trace[9]<255;
  $('patchCam').textContent=cameras[name]+'　·　帧 '+clip[at].frame;
  ctx.drawImage($('cam-'+name),0,0,w,h);
  const percent=b=>(100*b/255).toFixed(1)+'%';
  for(const j of [6,7,8,3,4,5,0,1,2]){
   const tag=document.createElement('span');
   tag.textContent=valid?percent(trace[j]):'—';
   tag.style.background='rgba(14,187,185,'+(.055+.92*Math.sqrt(trace[j]/255))+')';
   if(j===4)tag.style.border='1px solid #ffdb74';
   $('neighbors').append(tag)
  }
  if(!valid){
   $('reading').textContent=trace[10]===0?'LiDAR 在此格有较高回波，跳过地面读取。':'此格位于所选相机的地面视野之外。';return
  }
  const u=trace[9]/254,vv=trace[10]/254;
  const x0=Math.floor(u*24-.5),y0=Math.floor(vv*14-.5);
  ctx.lineWidth=2;ctx.strokeStyle='#effdffc9';
  for(const x of [x0,x0+1])for(const y of [y0,y0+1]){
   if(x>=0&&x<24&&y>=0&&y<14)ctx.strokeRect(x*w/24,y*h/14,w/24,h/14)
  }
  ctx.fillStyle='#ffe45e';ctx.strokeStyle='#272107';ctx.lineWidth=3;
  ctx.beginPath();ctx.arc(u*w,vv*h,8,0,Math.PI*2);ctx.fill();ctx.stroke();
  $('reading').textContent='历史权重 '+percent(level(id))+'　·　放弃读取 '+percent(255-level(id))+(at===0?'　·　首帧无历史':'')+(row.writing?'　·　当前写入 '+percent(atob(row.writing).charCodeAt(id*1024+cell)):'')
 },
 prepare(){
  if(/^\d{1,4}$/.test(Q.get('cell'))&&Number(Q.get('cell'))<1024){
   this.groundCell=Number(Q.get('cell'));$('patches').open=true
  }
  setSelect('patchArm',Q.get('patch'));
  $('patches').ontoggle=$('patchArm').onchange=()=>{this.patch();paint()};
  queueMicrotask(()=>this.connect());
  setSelect('viewpoint',Q.get('viewpoint'));setSelect('condition',Q.get('condition'));
  $('viewpoint').onchange=()=>{$('heat').checked=true;describe()};
  $('condition').onchange=()=>this.perFrame()
 },
 copy(params){
  if($('patches').open){
   params.set('cell',this.groundCell);params.set('patch',$('patchArm').value)
  }
  for(const k of ['viewpoint','condition'])params.set(k,$(k).value)},
 mode(){
  const direct=mode==='direct';
  $('heat').disabled=$('viewpoint').disabled=$('versus').options[3].disabled=direct;
  if(direct&&$('versus').value==='without_read')$('versus').value='camera'
 },
 initial(){
  const done=state.arms.context.done;
  if(done['dev-308'])return 'dev-308';
  return Object.keys(done).find(t=>state.arms.camera.done[t])
 },
 heat(ctx,k,project,z){
  if(!(this.patchModels||['camera','context']).includes(k)||mode!=='fused')return;
  if($('patches').open&&k===$('patchArm').value){
   const cell=this.groundCell,[x,y]=project(-8+((cell>>5)+1)*36/32,-16+cell%32);
   ctx.save();ctx.strokeStyle='#ffe469';ctx.lineWidth=4;ctx.setLineDash([]);ctx.strokeRect(x,y,z,z*36/32);
   ctx.lineWidth=2;ctx.setLineDash([7,5]);ctx.strokeRect(x-z,y-z*36/32,z*3,z*108/32);ctx.restore()
  }
  if(!$('heat').checked)return;
  const field=this.field?.()||'mass';
  const data=graphs[k]?.[at]?.[field];
  if(!data)return;
  const bytes=atob(data),v=$('viewpoint').value;
  ctx.save();ctx.fillStyle=field==='mass'?'#11d5ed':'#ffc05e';
  for(let i=0;i<1024;i++){
   const weight=v==='all'?Math.max(...[0,1,2,3].map(c=>bytes.charCodeAt(c*1024+i))):bytes.charCodeAt(+v*1024+i);
   if(!weight)continue;
   const [x,y]=project(-8+((i>>5)+1)*36/32,-16+i%32);
   ctx.globalAlpha=.46*weight/255;ctx.fillRect(x,y,z+.2,z*36/32+.2)
  }
  ctx.restore()
 },
 perFrame(){
  if(!clip)return;
  this.patch();
  if(location.hash==='#patches'&&!this.located&&tab==='replay'){
   this.located=true;
   requestAnimationFrame(()=>$('patches').scrollIntoView({block:'center'}))
  }
  const c=+$('condition').value;
  const angle=(v)=>v==null?'—':v.toFixed(3);
  const suggestion=(k,i)=>{
   const row=graphs[k]?.[at];
   if(!row)return '—';
   const a=angle(row.yaw[c][i]);
   return row.active[c][i]?'<b '+style(k)+'>'+a+'</b>':'<span class="muted">'+a+' · 沿用</span>'
  };
  $('yawTable').innerHTML=table(['相机','录制参考','输入','原版提示','高分辨率提示','独立版建议','共享版建议'],
   ['前视','左视','右视','后视'].map((name,i)=>{
    const yaw=[0,-90,90,180][i];
    return [name,yaw,yaw+(c?[1,-1,1,-1][i]:0),...['base','query'].map(k=>angle(graphs.control?.[at][k][c][i])),
      ...['camera','context'].map(k=>suggestion(k,i))]
   }));
  $('trace').textContent='帧 '+clip[at].frame+(at===0?' · 此段首帧无历史':'');
 },
 dashboard(){
  const p=state.paired,sta=state.arms,live=sta[this.focus].live;
  $('live').textContent='●　'+(this.shortName||'共享版')+' · '+fmt(live.steps)+' 步 · '+(live.device||'').toUpperCase();
  $('title').textContent=({result:'车道与有向拓扑 · 配对评测',training:'整模训练 · 活动进程',calibration:'粗标定与修正建议'})[tab]||'相机查询历史 MetisMap';
  $('badge').textContent=tab==='training'?'每次冻结独立评测':'第 '+fmt(state.target)+' 步　·　'+(p?'9,598 帧已配对':'按片段核验中');
  $('download').hidden=!p||tab==='training';
  $('bench').hidden=tab==='training'||tab==='calibration';
  $('bench').innerHTML=arms.map(k=>{
   const a=sta[k],m=(p?.summary[k]||a.summary)?.[mode];
   const bar='<div class="qline"><i style="background:'+colors[k]+';width:'+100*a.count/9598+'%"></i></div>';
   const info=a.model?'已完成 '+Object.keys(a.done).length+' / 43 段':a.live.steps<state.target?'训练至 '+fmt(a.live.steps)+' 步':'等待冻结权重';
   return '<div class="card"><h3 class="row" '+style(k)+'>'+method[k]+'<small class="right">'+fmt(a.count)+' / 9,598 帧</small></h3>'+bar+
     (m?'<div class="metric">'+['车道 F1','半米命中','连接召回'].map((t,j)=>'<div><small>'+t+'</small><b>'+[pct(m.f1),fmt(m.half),pct(m.successor_recall)][j]+'</b></div>').join('')+'</div>':'<small>'+info+'</small>')+'</div>'
  }).join('');
  if(tab==='training'){
   const phase={train:'训练中',sample:'路口抽检',dev:'轮末验证',paired:'已冻结',done:'已结束',switch:'切换设备'};
   $('trio').innerHTML=arms.map(k=>{
    const s=sta[k].live;
    const complete=k==='camera'&&s.steps>=state.target;
    return '<div class="card"><h3 class="row" '+style(k)+'>'+method[k]+'<small class="right">'+(complete?'已冻结':(s.device||'').toUpperCase()+' · '+(phase[s.phase]||s.phase))+'</small></h3><span class="big">'+fmt(s.steps)+'</span> 步　·　第 '+s.epoch+' 轮<p>'+fmt(s.frames)+' 帧　·　'+(s.speed||0).toFixed(2)+' 帧/秒</p><small>'+s.clip+'　·　'+new Date(s.updated*1000).toLocaleTimeString()+'</small></div>'
   }).join('');
   $('clock').textContent=(this.shortName||'共享版')+'已更新 '+fmt(live.steps-state.start)+' 步。最新批次的标定损失为 '+(live.losses?.calibration??0).toFixed(4)+'。训练损失和开发集角度误差使用不同量纲。';
   const scored=arms.filter(k=>sta[k].last);
   $('validation').innerHTML=box('轮末验证 · 各训练进程最近完成的一轮',scored.length?
    table(['模型','轮次','训练步数','验证帧数','车道 F1','半米命中','正确连接','连接召回'],scored.map(k=>{
     const r=sta[k].last,m=r.fused;
     return [method[k],r.epoch,fmt(r.step),fmt(r.n),pct(m.f1),fmt(m.half),fmt(m.true_edges),pct(m.successor_recall)]
    }))+'<p>此表按训练进程独立更新。回放与开发集对照固定使用第 55,040 步的副本。</p>':
    '<p>首轮验证结束后显示。冻结对照在开发集评测页单列。</p>');
   plot(live)
  }
  if(tab==='result')this.results(p);
  if(tab==='calibration')this.calibration(p)
 },
 results(p){
  if(!p){
   $('reviewTables').innerHTML=box('核对进度','<p>逐帧检查模型、录制哈希、时间戳、车道及连接计数。四组都完成前保留各自状态。</p>');
   $('caseList').innerHTML=table(['录制',...arms.map(k=>method[k])],state.clips.map(e=>[e.tag,...arms.map(k=>state.arms[k].done[e.tag]||'—')]));return
  }
  const pack=m=>[pct(m.f1),fmt(m.half)+' / '+fmt(m.target_lanes),fmt(m.true_edges)+' / '+fmt(m.target_edges),pct(m.successor_recall),fmt(m.fp_known),fmt(m.edges-m.fp_known-m.true_edges),fmt(m.repeated)];
  const headings=['模型','车道 F1','半米命中','正确连接','连接召回','已知误接','待核连接','重复车道'];
  let h=['fused','direct','projected'].map((key,i)=>box(['地图融合','仅当前帧','一秒前车道的里程计投影'][i],
   table(headings,arms.map(k=>['<b '+style(k)+'>'+method[k]+'</b>',...pack(p.summary[k][key])])))).join('');
  h+=box('相同权重切换历史读取',table(headings,['camera','context'].flatMap(k=>['without_read','fused'].map(s=>[method[k]+(s==='fused'?' · 开':' · 关'),...pack(p.summary[k][s])])) )+
   '<p>只开关当前帧新增的历史读取，保留原有时序融合和地图输入。已知误接要求两端配对且有明确负标注。待核连接包含端点未匹配或关系未知的情况。</p>');
  h+=box('共享版的增减 · 地图融合',table(['对照','半米净变化','连接净变化','新增正确','丢失正确','丢失时缺少端点','端点齐全但漏接'],
   Object.keys(p.ci).map(k=>{
    const d=p.causes[k+'Lost'],sum=o=>Object.values(o).reduce((a,b)=>a+b,0),lost=sum(d);
    return [method[k],sign(p.changes[k+'_half'].net),sign(p.changes[k+'_true_edges'].net),fmt(sum(p.causes[k+'Gained'])),fmt(lost),fmt(lost-(d.edgeMissing||0)),fmt(d.edgeMissing||0)]
   })));
  h+=box('共享版相对变化 · 95% 区间',table(['对照','半米命中率','连接召回','车道 F1'],
   Object.entries(p.ci).map(([k,d])=>[method[k],...[d.half_rate,d.connection,d.lane].map(bounds=>bounds.join(' 至 '))]))+
   '<p>单位为百分点。以 43 段录制为单位有放回抽样 5,000 次。跨零的区间无法确定变化方向。</p>');
  h+=box('跨帧身份 · 查询编号',table(['模型','相邻参考配对','两帧均命中','换号','编号保持率'],arms.map(k=>{
   const s=p.continuity[k];return [method[k],fmt(s.possible),fmt(s.both),fmt(s.switches),pct(1-s.switches/s.both)]
  })));
  if(p.panel){
   const titles={normal:'原来的 252 个摘要',three:'每台相机 1 个摘要',average:'其余三路等权均值',self:'只读本路摘要',off:'去掉该层残差'};
   h+=box('旧权重对四相机上下文的依赖 · 独立小样本',table(headings,Object.entries(p.panel.summary).map(([k,m])=>[titles[k],...pack(m)]))+
    '<p>高分辨率查询版固定权重，8 段各 24 帧。只改变同帧相机摘要的读取方法。此处的数字不能代表重新训练后的表现。</p>')
  }
  $('reviewTables').innerHTML=h;
  $('caseList').innerHTML=table(['片段','帧数','参考连接',...arms.map(k=>method[k])],
   p.clips.map(e=>['<button data-tag="'+e.tag+'">'+e.tag+'</button>',e.base.frames,e.base.target_edges,...arms.map(k=>e[k].true_edges)]));
  document.querySelectorAll('[data-tag]').forEach(b=>b.onclick=()=>{switchTo('replay');change(b.dataset.tag).catch(fault)})
 },
 calibration(p){
  const n=Object.values(state.control).reduce((a,b)=>a+b,0);
  let h=box('标定试验 · 录制参数为参考','<p>原版与高分辨率版完成 '+fmt(n)+' / 9,598 帧标定诊断。四路相机独立加入受控参数误差，原图、点云和进入当前帧前的历史相同。旧模型内部提示用于定位图像特征，未监督成物理标定输出。新模型的标定建议仅参与新增地图读取，不自动回写。</p>');
  if(p){
   const label={base:'原版内部提示',query:'高分辨率内部提示',camera:'独立版建议',context:'共享版建议',camera_internal:'独立版内部提示',context_internal:'共享版内部提示'};
   const metrics=['yaw_deg','pitch_deg','roll_deg','position_cm','fov_deg'];
   for(const [k,name] of Object.entries({nominal:'录制参数',yaw:'偏航 ±1°',mount:'偏航和俯仰各 ±1°，高度 +15 cm，水平视场 ±3°'})){
    const rows=Object.keys(label).map(a=>{
     const r=p.calibration[a][k],use=['camera','context'].includes(a);
     return ['<b '+(use?style(a):'')+'>'+label[a]+'</b>',...metrics.map(m=>r[m].toFixed(4)),use?pct(r.active/r.n):'—',k==='nominal'?'—':pct(r.improved/r.n)]
    });
    rows.unshift(['输入误差',...({nominal:[0,0,0,0,0],yaw:[1,0,0,0,0],mount:[1,1,0,15,3]})[k],'—','—']);
    h+=box(name,table(['平均绝对误差','偏航 °','俯仰 °','横滚 °','位置 cm','视场 °','启用率','偏航改善率'],rows))
   }
   h+=box('统计口径','<p>每个条件共 38,392 个相机帧。位置为平移向量误差的模长。无支持时沿用输入，这些相机帧仍计入均值。启用率只表示有足够地面回波和历史支持。扰动逐帧注入，未在多车或持续安装偏差下验证。车道和连接指标使用录制参数。</p>')
  }
  if(p?.per_camera){
   const sub=(k,i)=>p.per_camera[k].yaw_mae[i].map(v=>v.toFixed(4));
   h+=box('逐相机偏航平均绝对误差 · 度',table(['标定建议','输入','前视','左视','右视','后视'],['camera','context'].flatMap(k=>
    ['无扰动','偏航 ±1°','综合扰动'].map((t,i)=>[method[k],t,...sub(k,i)]))))
  }
  if(p?.per_camera?.context?.yaw_response){
   h+=box('模型是否跟随标定变化 · 共享版',table(['相机','无扰动修正 °','受扰动修正 °','两次修正差的绝对均值 °','固定原修正时的误差 °','重新估计时的误差 °'],
     ['前视','左视','右视','后视'].map((t,i)=>{
      const c=p.per_camera.context,r=c.yaw_response;
      return [t,...[r.nominal_signed[i],r.perturbed_signed[i],r.absolute_change[i],r.frozen_nominal_mae[i],c.yaw_mae[1][i]].map(v=>v.toFixed(4))]
     }))+'<p>同一帧先使用录制标定求出建议修正量，随后按相机加入 +1°、−1°、+1°、−1°。最后两列对比直接沿用原修正量和重新估计的差别。前两列保留修正方向。</p>')
  }
  $('calTables').innerHTML=h
 }
};
