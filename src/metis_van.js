/* Ego axes in metres. Project the vehicle through the same camera as the point cloud. */
'use strict';
const MetisVan=(()=>{
 function draw(ctx,project){
  ctx.save();ctx.globalAlpha=1;ctx.setLineDash([]);
  function face(points,color,two=false){
   const q=points.map(project);
   if(q.some(p=>p[2]<.2))return;
   const a=q.map(([x,y,d])=>[x/d,y/d]);
   if(!two&&a.reduce((sum,[x,y],i)=>sum+x*a[(i+1)%a.length][1]-y*a[(i+1)%a.length][0],0)<=0)return;
   ctx.beginPath();ctx.moveTo(...a[0]);
   for(const p of a.slice(1))ctx.lineTo(...p);
   ctx.closePath();ctx.fillStyle=color;ctx.fill();
   ctx.strokeStyle=color;ctx.lineWidth=.48;ctx.stroke()
  }
  function loop(x0,x1,w,z,r){
   const line=[];
   for(let k=0;k<4;k++){
    const x=k===1||k===2?x1-r:x0+r,y=k<2?r-w:w-r;
    for(let j=0;j<=3;j++){
     const a=Math.PI*(1+k/2+j/6);
     line.push([x+r*Math.cos(a),y+r*Math.sin(a),z])
    }
   }
   return line
  }
  function skin(a,b,colors){
   for(let i=0;i<a.length;i++){
    const j=(i+1)%a.length;
    face([a[i],a[j],b[j],b[i]],colors[Math.floor((i+1)/4)%4])
   }
  }
  const pearl=['#bbccdb','#e4eff8','#cedce7','#bacad7'],edge=['#8199aa','#93acbf','#92abba','#738798'];
  face(loop(-3.16,3.1,1.16,.01,.48),'#07101ac9');
  for(const y of [-1,1])for(const x of [-1.98,1.95]){
   for(const [r,c] of [[.416,'#0a121d'],[.26,'#acbecb'],[.19,'#435464'],[.1,'#c4d4dc']]){
    const ring=Array.from({length:22},(_,i)=>{
     const t=i*Math.PI/11;
     return [x+r*Math.cos(t),1.024*y,.417+y*r*Math.sin(t)]
    });
    face(ring,c)
   }
  }
  const base=loop(-3.01,3.01,.99,.36,.26),sill=loop(-2.98,2.99,1.00,.61,.24),
   belt=loop(-2.96,2.90,1.00,1.27,.24),hood=loop(-2.96,2.76,.97,1.43,.22),
   dash=loop(-2.96,2.32,.97,1.46,.20),top=loop(-2.90,1.58,.925,2.39,.21),
   rim=loop(-2.82,1.45,.83,2.54,.19);
  skin(base,sill,['#25394a','#35495c','#344758','#263442']);
  skin(sill,belt,pearl);skin(belt,hood,edge);skin(hood,dash,pearl);skin(dash,top,pearl);
  function front(x,z,w){return [[x,-w,z],[x,w,z]]}
  function panel(a,b,c,back=false){const f=[...a,...b.slice().reverse()];face(back?f.reverse():f,c)}
  panel(front(2.325,1.46,.895),front(1.58,2.393,.805),'#101e30');
  panel(front(2.26,1.55,.83),front(1.645,2.32,.76),'#23455b');
  panel(front(1.96,1.94,.80),front(1.645,2.32,.76),'#3e657b');
  panel(front(2.963,.80,.56),front(2.925,1.18,.61),'#192839');
  panel(front(2.952,.96,.53),front(2.949,1.018,.53),'#9ab2bd');
  panel(front(-2.967,.65,.019),front(-2.91,2.39,.019),'#5d7183',true);
  panel(front(-2.98,.51,.23),front(-2.971,.67,.23),'#ffe492',true);
  for(const y of [-1,1]){
   const side=(pts,c)=>face(pts.map(([x,z])=>[x,y*(1.013-(z-1.3)*.073),z]),c);
   const paint=(pts,c)=>side(y<0?pts:pts.slice().reverse(),c);
   paint([[.46,1.46],[2.19,1.46],[1.51,2.29],[.46,2.29]],'#142738');
   paint([[.59,1.57],[1.98,1.57],[1.46,2.18],[.59,2.18]],'#395d72');
   paint([[-2.66,.89],[2.57,.89],[2.61,1.06],[-2.66,1.06]],'#008c90');
   paint([[-2.63,1.58],[.11,1.58],[.11,2.20],[-2.63,2.20]],'#dce7ef');
   paint([[.58,1.25],[.92,1.25],[.92,1.32],[.58,1.32]],'#26384a');
   const band=(x,z,a,b)=>[[x,y*a,z],[x,y*b,z]].sort((u,v)=>u[1]-v[1]);
   panel(band(-2.958,1.35,.08,.72),band(-2.919,2.17,.08,.70),'#284052',true);
   panel(band(-2.94,1.98,.08,.71),band(-2.919,2.17,.08,.70),'#446379',true);
   panel(band(-2.978,.87,.78,.93),band(-2.94,1.66,.78,.91),'#ff4956',true);
   panel(band(2.918,1.08,.63,.9),band(2.76,1.43,.59,.84),'#e6faff');
   face([[1.82,.94*y,1.54],[1.94,1.27*y,1.54],[2.18,1.23*y,1.58],[2.15,.94*y,1.65]],'#2e4251',true)
  }
  skin(top,rim,pearl);face(rim,'#edf4f8');
  for(const y of [-.67,-.43,.43,.67]){
   face([[-2.58,y-.022,2.55],[.20,y-.022,2.55],[.20,y+.022,2.55],[-2.58,y+.022,2.55]],'#b6c8d6')
  }
  const logo=[[-.34,-.54],[.37,-.31],[.37,-.17],[-.04,0],[.37,.17],[.37,.31],[-.34,.54],[-.34,.36],[.10,.23],[-.31,.05],[-.31,-.05],[.10,-.23],[-.34,-.36]];
  face(logo.map(([x,y])=>[x+.76,y,2.56]),'#037e83',true);
  face([[-2.88,-.33,2.49],[-2.78,-.33,2.55],[-2.78,.33,2.55],[-2.88,.33,2.49]],'#fc4f59');
  ctx.restore()
 }
 return {draw}
})();
