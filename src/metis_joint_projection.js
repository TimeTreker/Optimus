/* Camera and LiDAR review. Operates only on direct predictions and time-matched returns. */
const Projection = (()=>{
 const colors={occ:'#ff5069',free:'#26e8a9',road:'#ffca57',lanes:'#52ceff',paint:'#ff93e2',cloud:'#def3ff'};
 const cache=new Map();
 let rig;
 async function json(url){const res=await fetch(url,{cache:'no-store'});if(!res.ok)throw Error(url+' '+res.status);return res.json()}
 function heightField(a,plane){
   return function ground(x,y){
    const u=(x+8)*64/36,v=(y+16)*2;
    if(u<0||u>64||v<0||v>64)return plane[0]*x+plane[1]*y+plane[2];
    const i=Math.min(63,Math.floor(u)),j=Math.min(63,Math.floor(v)),t=u-i,s=v-j,b=i*65+j;
    return ((a[b]*(1-s)+a[b+1]*s)*(1-t)+(a[b+65]*(1-s)+a[b+66]*s)*t)/1000;
   }
 }
 async function get(tag){
  if(!rig)rig=json('projection-rig.json');
  if(!cache.has(tag))cache.set(tag,(async()=>{
   const calibration=await rig,meta=calibration.frames[tag];
   if(!meta)throw Error('找不到同帧点云 '+tag);
   const res=await fetch(tag+'-lidar.bin');
   if(!res.ok)throw Error('读取点云失败');
   const a=new Int16Array(await res.arrayBuffer());
   if(a.length!==4225+4*meta.points)throw Error('点云与标定记录不一致');
   const points=[];
   for(let i=4225;i<a.length;i+=4)points.push([a[i]*.01,a[i+1]*.01,a[i+2]*.01,a[i+3]*.001]);
   const ground=heightField(a,meta.plane);
   return {tag,points,ground,views:calibration.views,meta};
  })());
  return cache.get(tag)
 }
 const xy=(i,j)=>[i*36/64-8,j*.5-16];
 function regions(r){
  const road=new Set(r.surface||[]),ground=new Set([...r.free,...(r.outside||[])]),curves=[];
  // Marching squares at the midpoint of neighbouring road probabilities after thresholding.
  if(r.surface)for(let i=0;i<63;i++)for(let j=0;j<63;j++){
   const a=i*64+j,ix=[a,a+1,a+65,a+64],features=ix.map(k=>road.has(k)),ends=[];
   const nodes=[[.5,1],[1,1.5],[1.5,1],[1,.5]];
   for(let k=0;k<4;k++)if(features[k]!==features[(k+1)%4])ends.push(xy(i+nodes[k][0],j+nodes[k][1]));
   if(ends.length===4&&features[0])ends.push(ends.shift());
   for(let q=0;q<ends.length;q+=2)curves.push({p:[ends[q],ends[q+1]],supported:ix.some(k=>ground.has(k))});
  }
  return curves;
 }
 function projection(data,name,ctx){
  if(name==='lidar'){
   const w=ctx.canvas.width,h=ctx.canvas.height,z=Math.min(w/32,h/36);
   return p=>[(w*.5+p[1]*z),(h*.5+(10-p[0])*z),1];
  }
  const m=data.views[name].matrix;
  return p=>{
   const [x,y]=p,z=p.length>2?p[2]:data.ground(x,y);
   return m.map(c=>x*c[0]+y*c[1]+z*c[2]+c[3]);
  };
 }
 function clip(a,b){
  const t=(.35-a[2])/(b[2]-a[2]);
  return [a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1]),.35];
 }
 const project=(ctx,p,draw)=>draw?ctx.lineTo(p[0]/p[2],p[1]/p[2]):ctx.moveTo(p[0]/p[2],p[1]/p[2]);
 function draw(ctx,view,r,data,opt,base){
  if(!data||data.tag!==r.tag)throw Error('相机与预测帧号不符');
  const {width:w,height:h}=ctx.canvas,top=view==='lidar',scale=top?w/480:1;
  const P=projection(data,view,ctx);
  ctx.save();ctx.lineJoin='round';ctx.lineCap='round';
  if(!top)ctx.drawImage(base,0,0,w,h);
  else{
   ctx.fillStyle='#081522';ctx.fillRect(0,0,w,h);ctx.strokeStyle='#1b3144';ctx.lineWidth=1.2;
   ctx.beginPath();
   for(let i=-15;i<=15;i+=5){project(ctx,P([-8,i]),false);project(ctx,P([28,i]),true)}
   for(let i=-5;i<=25;i+=5){project(ctx,P([i,-16]),false);project(ctx,P([i,16]),true)}
   ctx.stroke();
  }
  function polygon(points){
   const list=points.map(P);
   let a=list.at(-1),start=false;
   for(const b of list){
    if((a[2]>=.35)!==(b[2]>=.35)){project(ctx,clip(a,b),start);start=true}
    if(b[2]>=.35){project(ctx,b,start);start=true}
    a=b;
   }
   if(start)ctx.closePath()
  }
  function path(pts){
   for(let i=1;i<pts.length;i++){
    const a=P(pts[i-1]),b=P(pts[i]);
    if(a[2]<.35&&b[2]<.35)continue;
    project(ctx,a[2]<.35?clip(a,b):a,false);project(ctx,b[2]<.35?clip(b,a):b,true)
   }
  }
  function layer(cells,tint,opacity){
   ctx.beginPath();
   for(const k of cells){
    const i=Math.floor(k/64),j=k%64;
    polygon([xy(i,j),xy(i+1,j),xy(i+1,j+1),xy(i,j+1)])
   }
   ctx.fillStyle=ctx.strokeStyle=tint;ctx.lineWidth=.45*scale;
   ctx.globalAlpha=opacity;ctx.fill();ctx.stroke()
  }
  if(!opt.raw){
   if(opt.free)layer(r.free,colors.free,.35);
   if(opt.occ)layer(r.occupancy||r.occupied,colors.occ,.69);
  }
  if(top||(!opt.raw&&opt.cloud)){
   ctx.globalAlpha=top?.82:.87;
   const d=top?1.7*scale:1.7;
   for(const v of data.points){
    const [u,t,z]=P(v),x=u/z,y=t/z;
    if(z<.35||x<0||x>=w||y<0||y>=h)continue;
    const raised=v[2]-data.ground(v[0],v[1])>.22;
    ctx.fillStyle=raised?'#f9f9ff':top?'#7e99b5':'#81b2e4';
    ctx.fillRect(x-d*.5,y-d*.5,d,d);
   }
  }
  if(!opt.raw){
   if(opt.lanes){
    ctx.globalAlpha=.92;ctx.strokeStyle=colors.lanes;ctx.lineWidth=1.45*scale;
    ctx.beginPath();for(const lane of r.lanes.lanes)path(lane.p);ctx.stroke()
   }
   if(opt.paint){
    ctx.globalAlpha=.94;
    for(const v of r.vectors){
     if(v.geometry==='Point'||v.kind==='traffic_control_signal')continue;
     ctx.beginPath();path(v.points);
     ctx.strokeStyle=v.kind==='edge_line'?'#ffa842':colors.paint;
     ctx.lineWidth=(v.kind==='edge_line'?2:1.3)*scale;ctx.stroke()
    }
   }
   if(opt.road&&r.surface){
    const contours=regions(r);
    for(const confirmed of [false,true]){
     ctx.globalAlpha=confirmed?1:.57;
     ctx.beginPath();for(const c of contours)if(c.supported===confirmed)path(c.p);
     ctx.strokeStyle='#422e17';ctx.lineWidth=(confirmed?3.6:2.3)*scale;ctx.stroke();
     ctx.strokeStyle=colors.road;ctx.lineWidth=(confirmed?2.3:1.25)*scale;ctx.stroke()
    }
   }
  }
  if(top){
   ctx.globalAlpha=1;const [x,y]=P([0,0]),z=Math.min(w/32,h/36);ctx.translate(x,y);ctx.scale(z,z);
   ctx.fillStyle='#e3f2ff';ctx.strokeStyle='#153857';ctx.lineWidth=.12;ctx.beginPath();
   ctx.roundRect(-.994,-2.958,1.988,5.916,[.48,.48,.16,.16]);ctx.fill();ctx.stroke();
   ctx.fillStyle='#294e68';ctx.fillRect(-.81,-2.32,1.62,.76);ctx.fillStyle='#fa5764';ctx.fillRect(-.8,2.7,1.6,.17);
   ctx.strokeStyle='#719ab7';ctx.strokeRect(-.8,-1.06,1.6,3.52)
  }
  ctx.restore();ctx.canvas.dataset.frame=r.frame;
 }
 return {draw,get,colors,regions,json,heightField};
})();

// Shared ego geometry and map coordinate system for both review pages.
const MapArt=(()=>{
const sprinter={length:5.9151387214660645,width:1.988406777381897,centerX:-.010567779652774334};
const body=`<g stroke-linejoin="round" stroke-linecap="round">
 <path fill="#f9fcff" stroke="#142f45" stroke-width="2.8" d="M-18.6 53V-39Q-18.6-55-11-57.5Q0-59.7 11-57.5Q18.6-55 18.6-39V53Q18.6 58.6 13 58.6H-13Q-18.6 58.6-18.6 53Z"/>
 <path fill="#b6cde0" d="M-17-37L-12-53Q0-56 12-53L17-37V52H-17Z"/>
 <path fill="#f8fbff" d="M-13-39L-9-52Q0-54 9-52L13-39Z"/>
 <path stroke="#152e46" stroke-width="2.5" fill="none" d="M-7-56H7M-17-34L-19-33M17-34L19-33"/>
 <path stroke="#ffbe30" stroke-width="3.4" d="M-14-51L-11-54M14-51L11-54"/>
 <path fill="#13334d" d="M-16-40Q0-45 16-40L17-24Q0-28-17-24Z M-17-21L-14-22V-8L-17-6Z M17-21L14-22V-8L17-6Z"/>
 <path fill="#486e89" d="M-14-38Q-5-40 5-40L-5-28H-14Z"/>
 <rect x="-13" y="-24" width="26" height="76" rx="4" fill="#fff"/>
 <path stroke="#759ab0" stroke-width="1.5" d="M-11-10H11M-9-4V43M9-4V43M-4 12V43M4 12V43"/>
 <path stroke="#296289" stroke-width="2" d="M-15 0V45M15 0V45"/>
 <path stroke="#16364e" stroke-width="2.8" d="M-15 52H15M0 52V57"/>
 <path stroke="#f03739" stroke-width="4.4" d="M-15 51V55M15 51V55"/>
</g>`;
function egoMarker(wide){
 const {length,width,centerX}=sprinter;
 const van=`<g class="egoVan" role="img" aria-label="Sprinter 厢式物流车，车头朝上"
  transform="translate(320 ${560-20*centerX}) scale(${20*width/40} ${20*length/120})">
  <title>Mercedes-Benz Sprinter · 车长 5.915 m，车宽 1.988 m · 车头朝上</title>${body}</g>`;
 return van+`<circle class="egoOrigin" cx="320" cy="560" r="${wide?5.2:3.6}" fill="#fff" stroke="#142f45" stroke-width="${wide?3.6:2.4}"><title>自车原点 (0, 0)</title></circle>`;
}
const tint=['#ffbd76','#63d8ff'], grid=(ix,n)=>[320+((ix%n)/n-.5)*640,560-(-8+Math.floor(ix/n)*36/n)*20];
const xy=([x,y])=>[320+20*y,560-20*x];
function overlay(cells,n,colour,alpha){
 const d=cells.map(k=>'M'+grid(k,n)+'h'+640/n+'v-'+720/n+'h-'+640/n+'Z').join('');
 return '<path d="'+d+'" fill="'+colour+'" opacity="'+alpha+'"/>';
}
function line(p,c,w,dash='',arrow=false){
 if(!p.length)return '';
 const points=p.map(xy);
 let out='<polyline fill="none" stroke="'+c+'" stroke-linejoin="round" stroke-linecap="round" stroke-width="'+w+'" stroke-dasharray="'+dash+'" points="'+points.join(' ')+'"/>';
 if(arrow&&points.length>1){
  const i=Math.ceil(points.length*.64)-1,a=points[i],b=points[Math.max(0,i-1)];
  out+='<path fill="'+c+'" transform="translate('+a+') rotate('+Math.atan2(a[1]-b[1],a[0]-b[0])*180/Math.PI+')" d="M8 0 -6 -5 -3 0 -6 5Z"/>';
 }
 return out;
}

function graph(g,colour,w,project=p=>p,dash='',edges=true){
 const pts=new Map(g.lanes.map(v=>[v.id,v.p.map(project)]));
 let s='';
 for(const v of g.lanes){
  s+='<g><title>候选 #'+v.id+' · 置信度 '+v.s.toFixed(3)+'</title>'+line(pts.get(v.id),colour,w,dash,true)+'</g>';
 }
 if(edges)for(const [a,b] of g.edges){
  const u=pts.get(a).at(-1),v=pts.get(b)[0],[x,y]=xy(v);
  s+='<g><title>有向连接 #'+a+' → #'+b+'</title>'+line([u,v],'#ff96c7',w*1.12,'',true)+'<circle cx="'+x+'" cy="'+y+'" r="'+w*1.38+'" fill="#ffd1e8"/></g>'
 }
 return s
}
function previousPoint([dx,dy,a]){
 const c=Math.cos(a),s=Math.sin(a);
 return ([x,y])=>[(x-dx)*c+(y-dy)*s,(y-dy)*c-(x-dx)*s]
}
function base(id,all,w){
 return '<defs><pattern id="'+id+'Grid" width="100" height="100" patternUnits="userSpaceOnUse" x="20" y="60"><path d="M100 0H0V100" stroke="#23394b" fill="none" stroke-width="'+w+'"/></pattern></defs>'+
 '<rect x="-320" y="-540" width="1280" height="1740" fill="url(#'+id+'Grid)"/>'+
 (all?'<rect width="640" height="720" fill="#45acdd" fill-opacity=".045" stroke="#52b9de" stroke-width="3" stroke-dasharray="11 7"/>':'')
}
function present(id,all,frame,shapes){
 const svg=document.getElementById(id);
 svg.setAttribute('viewBox',all?'-320 -540 1280 1740':'0 0 640 720');
 svg.dataset.frame=frame;
 svg.innerHTML=base(id,all,all?2:1.25)+shapes+egoMarker(all)+'<g class="marker"></g>'
}
function nearest(g,x,y){
 let distance=Infinity,v;
 for(const lane of g.lanes){
  for(let i=1;i<lane.p.length;i++){
   const [a,b]=lane.p[i-1],[c,d]=lane.p[i],u=c-a,h=d-b;
   const t=Math.max(0,Math.min(1,((x-a)*u+(y-b)*h)/(u*u+h*h||1)));
   const l=Math.hypot(x-a-t*u,y-b-t*h);
   if(l<distance){distance=l;v=lane}
  }
 }
 return v?'#'+v.id+'　'+distance.toFixed(2)+' m　'+Math.round(v.s*100)+'%':'无候选'
}
return {egoMarker,tint,xy,overlay,line,graph,previousPoint,present,nearest};
})();
