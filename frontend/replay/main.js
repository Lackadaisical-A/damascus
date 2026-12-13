import {enableLibrary} from './library.js'
import * as T from 'three'
import {loadSO101, setRobotPose} from '../src/robot/so101'
import session from './session.json'
import word from '@fontsource-variable/manrope/files/manrope-latin-wght-normal.woff2?url'
import mono from '@fontsource-variable/atkinson-hyperlegible-mono/files/atkinson-hyperlegible-mono-latin-wght-normal.woff2?url'
import symbol from '../public/symbol.svg?url'
const $=id=>document.getElementById(id), stage=$('player'), c=document.querySelector('canvas'),ctx=c.getContext('2d',{alpha:false})
const {traces,policy}=session, real=traces[2], W=1920,H=1080,logo=new Image()
const white='#fdfaff',ink='#120d1a',muted='#b7afc9',plum='#d9b3ff',mint='#7aefd3',gold='#ffca70',line='#383241'
let mode=2,playing=true,at=real.frames[0][0],rate=2,turn=0,drag=null,tilt=0,zoom=1,mark=false,done=false
const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x)),V=(...x)=>new T.Vector3(...x),A=r=>V(...r)
const mm=(i,j)=>Math.hypot(...traces[i].frames[0].slice(7,9).map((v,n)=>v-traces[j].frames[0][n+7]))*1000
const one=(v)=>v.toFixed(1)
const titles=['First example','Second example','Robot run']
const x0=i=>traces[i].frames[0][0], x1=i=>traces[i].frames.at(-1)[0]
function sample(i,t){
 const f=traces[i].frames
 let ix=f.findIndex(r=>r[0]>=t)
 if(ix<0)return f.at(-1)
 if(ix===0)return f[0]
 const a=f[ix-1],b=f[ix],p=(t-a[0])/(b[0]-a[0])
 return a.map((n,j)=>n+(b[j]-n)*p)
}
const label=(s,x,y,size=28,color=white,weight=600,mon=false,align='left')=>{
 ctx.fillStyle=color;ctx.font=weight+' '+size+'px '+(mon?'Mono':'Manrope')+',sans-serif'
 ctx.textAlign=align;ctx.textBaseline='middle';ctx.fillText(s,x,y)
}
function box(x,y,w,h,r,bg,stroke=null){
 ctx.beginPath();ctx.roundRect(x,y,w,h,r)
 if(bg){ctx.fillStyle=bg;ctx.fill()}
 if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=1.6;ctx.stroke()}
}
function pt(x,y,r,col){ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=col;ctx.fill()}
function line2(x,y,x2,y2,col,width=2){ctx.beginPath();ctx.lineCap='round';ctx.moveTo(x,y);ctx.lineTo(x2,y2);ctx.strokeStyle=col;ctx.lineWidth=width;ctx.stroke()}
const colorM=(color,roughness=.37,metalness=.17)=>new T.MeshStandardMaterial({color,roughness,metalness})
const mesh=(g,m)=>new T.Mesh(g,m)
function cyl(radius,h,z,m){
 const obj=mesh(new T.CylinderGeometry(radius,radius,h,80),m)
 obj.rotation.x=Math.PI/2;obj.position.z=z;return obj
}
const scene=new T.Scene(),camera=new T.PerspectiveCamera(29,1320/760,.005,6)
const ring=new T.Group(),stand=new T.Group(),route=new T.Group(),candidates=new T.Group()
let renderer,bot
function light(pos,col,p){const l=new T.DirectionalLight(col,p);l.position.set(...pos);scene.add(l)}
function initWorld(){
 renderer=new T.WebGLRenderer({antialias:true,alpha:true,powerPreference:'high-performance',preserveDrawingBuffer:true})
 renderer.setSize(1584,912,false);renderer.setClearColor(0,0);camera.up.set(0,0,1)
 bot.traverse(o=>{
  if(!o.isMesh)return
  let link=o;while(link&&!link.isURDFLink)link=link.parent
  const jaw=/gripper|jaw/.test(link?.name||'')
  o.material=o.userData.motor?colorM(0x40364e,.31,.46):jaw?colorM(0xfb80d5,.32,.17):colorM(0xc19aff,.27,.3)
 })
 scene.add(bot,ring,stand,route,candidates,new T.HemisphereLight(0xfff9ff,0x786591,1.2))
 light([.2,-1,1.4],0xfff8fa,2.4);light([-.2,1,.2],0x9edaff,2.8);light([.5,1,1],0xff58bd,1.8)
 const grid=new T.GridHelper(1.6,40,0x827698,0x6a587a);grid.rotation.x=Math.PI/2
 grid.position.set(.16,.08,-.1836);grid.material.transparent=true;grid.material.opacity=.34;scene.add(grid)
 const m=colorM(0x70eace,.23,.26),m2=colorM(0xffba4a,.26,.21)
 stand.add(cyl(.045,.006,.003,m),cyl(.008,.070,.041,m))
 let profile=[[.014,0],[.019,0],[.02,.001],[.02,.017],[.019,.018],[.015,.018],[.014,.017],[.014,0]]
 const tor=mesh(new T.LatheGeometry(profile.map(([r,z])=>new T.Vector2(r,z)),96),m2)
 tor.rotation.x=Math.PI/2;ring.add(tor)
 const support=mesh(new T.BoxGeometry(.11,.095,.182),new T.MeshStandardMaterial({color:0x716184,transparent:true,opacity:.18}))
 support.position.set(.01,0,-.092);scene.add(support)
 const floor=new T.Mesh(new T.PlaneGeometry(1.8,1.8),new T.ShadowMaterial({opacity:.45}));floor.position.z=-.184;scene.add(floor)
 traces.forEach((tr,i)=>{
  const group=new T.Group();route.add(group)
  const points=tr.frames.filter(row=>i===2||row[0]>=1.5).map(row=>A(row.slice(10)))
  const curve=new T.CatmullRomCurve3(points)
  const tube=mesh(new T.TubeGeometry(curve,180,.00092,5,false),new T.MeshBasicMaterial({color:i===2?mint:gold,transparent:true,opacity:.66}))
  group.add(tube)
  for(let j=0;j<points.length;j+=i===2?1:4){
   const dot=mesh(new T.SphereGeometry(.00165,10,8),new T.MeshBasicMaterial({color:0xfef6ff}));dot.position.copy(points[j]);group.add(dot)
  }
 })
 policy.forEach(q=>{
  const group=new T.Group()
  for(const [j,point] of q.path.entries()){
   const dot=mesh(new T.SphereGeometry(j===q.chosen?.0031:.0017,14,8),new T.MeshBasicMaterial({color:j===q.chosen?gold:0xff96df}))
   dot.position.copy(A(point));group.add(dot)
  }
  group.add(new T.Line(new T.BufferGeometry().setFromPoints(q.path.map(A)),new T.LineBasicMaterial({color:0xff94db})));candidates.add(group)
 })
}
const phases=['Descend','Pinch the rim','Carry to peg','Release']
const query=t=>policy.filter(q=>q.t<=t+.001).length-1
function draw(i,t,angle=0,view=0,mag=1){
 const row=sample(i,t),q=i===2?query(t):-1
 setRobotPose(bot,row.slice(1,7));ring.position.copy(A(row.slice(7,10)))
 // End the two human traces when the detected pinch is released.
 ring.visible=i===2||t<(i===0?14.8:15.4);stand.position.copy(A(traces[i].peg))
 route.children.forEach((g,k)=>g.visible=k===i)
 candidates.children.forEach((g,k)=>g.visible=k===q)
 const target=V(.162,.075,.017);const az=2.43+angle,el=.235+view
 const dir=V(Math.sin(az)*Math.cos(el),Math.cos(az)*Math.cos(el),Math.sin(el))
 const detail=clamp((mag-1.04)/1.32)
 target.lerp(V(.219,.105,-.112),detail)
 camera.position.copy(target).addScaledVector(dir,1.15/mag)
 camera.lookAt(target);camera.updateMatrixWorld();renderer.render(scene,camera)
 ctx.fillStyle='#0b0a11';ctx.fillRect(0,0,W,H)
 const g=ctx.createRadialGradient(625,385,8,650,400,965);g.addColorStop(0,'#292035');g.addColorStop(.7,'#14121d');g.addColorStop(1,'#0e0c14')
 box(44,138,1320,760,32,g,line)
 ctx.save();ctx.clip();ctx.drawImage(renderer.domElement,44,138,1320,760)
 const fade=ctx.createLinearGradient(0,765,0,900);fade.addColorStop(0,'#100e1900');fade.addColorStop(1,'#100e19f5');ctx.fillStyle=fade;ctx.fillRect(44,765,1320,135);ctx.restore()
 ctx.drawImage(logo,48,30,66,66);label('Damascus',129,65,42,white,800)
 line2(369,47,369,83,line);label('Skill library',398,66,29,muted)
 label('/',565,66,28,'#696174');label('Ring on peg',599,66,29,white,700)
 box(1592,32,282,65,33,mark?'#362944':'#211c2a',mark?plum:line)
 label(mark?'Saved to library':'+   Save skill',1733,65,26,mark?plum:white,700,false,'center')
 pt(89,188,7,i===2?mint:gold);label(i===2?'RUN REPLAY':'PAUL REPLAY',111,188,23,i===2?mint:gold,600,true)
 label('SO-101   /   DIGITAL TWIN',1320,188,21,muted,500,true,'right')
 for(const [x,color,title] of [[88,gold,'Ring'],[238,mint,'Peg'],[374,plum,'Gripper']]){pt(x,852,7,color);label(title,x+20,853,25)}
 label('Drag to orbit',1313,853,23,muted,500,false,'right')
 label('Compare takes',1416,177,38,white,800)
 traces.forEach((tr,k)=>{
  const y=228+k*110;box(1412,y,462,94,19,i===k?'#342445':'#18151f',i===k?'#b087dd':line)
  label(k<2?'0'+(k+1):'IP',1441,y+46,26,i===k?plum:muted,600,true)
  label(titles[k],1506,y+46,27,i===k?white:'#e6dfed',700);label(one(x1(k))+' s',1849,y+47,22,i===k?plum:muted,500,true,'right')
 })
 if(i===2){
  label('Instant Policy',1416,602,33,white,800);label('4 calls',1860,604,22,plum,600,true,'right')
  phases.forEach((s,k)=>{
    const y=673+k*63
    if(k<3)line2(1430,y+10,1430,y+52,k<q?mint:line,2)
    if(k===q)pt(1430,y,15,'#21423d')
    pt(1430,y,7,k<=q?mint:'#5d5469');label(s,1460,y+1,26,k<=q?white:muted,650)
    label(one(policy[k].t)+' s',1858,y+1,22,k===q?mint:muted,500,true,'right')
  })
 }else{
  label('Pickup shift',1416,611,32,white,750);label(one(mm(i,2))+' mm',1410,709,78,gold,700)
  label('from this example to the run',1417,791,27,muted,550)
  label('Ring diameter    40 mm',1417,858,24,plum,500,true)
 }
 box(44,936,1830,105,25,'#17141f',line);pt(108,989,34,plum)
 if(playing){box(99,977,6,24,2,ink);box(111,977,6,24,2,ink)}else{ctx.beginPath();ctx.moveTo(102,976);ctx.lineTo(122,989);ctx.lineTo(102,1002);ctx.fillStyle=ink;ctx.fill()}
 label(one(t)+' s',170,989,25,white,500,true)
 const x=310+(t-x0(i))/(x1(i)-x0(i))*1268
 line2(310,989,1578,989,'#463d56',7);line2(310,989,x,989,plum,7)
 if(i===2)for(const dec of policy){const a=310+(dec.t-x0(i))/(x1(i)-x0(i))*1268;line2(a,976,a,1002,mint,3)}
 pt(x,989,11,white);label(one(x1(i))+' s',1614,989,24,muted,500,true)
 box(1761,959,83,57,14,'#2c2439');label(rate+'×',1803,989,26,plum,650,true,'center')
}
function control(name,x,y,w,h,click,slider=false){
 const a=document.createElement(slider?'input':'button');a.setAttribute('aria-label',name)
 if(slider){a.type='range';a.min=0;a.max=1000;a.oninput=()=>{playing=false;at=x0(mode)+Number(a.value)/1000*(x1(mode)-x0(mode))}}
 else a.onclick=click
 Object.assign(a.style,{left:x/W*100+'%',top:y/H*100+'%',width:w/W*100+'%',height:h/H*100+'%'})
 stage.append(a);return a
}
function start(){
 try{const saved=JSON.parse(localStorage.getItem('damascus.ring')||'null');if(saved&&[0,1,2].includes(saved.mode)&&Number.isFinite(saved.at)){mark=true;mode=saved.mode;at=clamp(saved.at,x0(mode),x1(mode));playing=false}}catch{}
 const params=new URLSearchParams(location.search),take=Number(params.get('take'))-1,spot=Number(params.get('time'))
 if([0,1,2].includes(take)&&Number.isFinite(spot)){mode=take;at=clamp(spot,x0(mode),x1(mode));playing=false}
 enableLibrary(()=>{playing=false},()=>[mode,at,titles[mode]])
 const save=control('Save this skill and playhead locally',1592,32,282,65,()=>{
  try{mark=!mark;if(mark)localStorage.setItem('damascus.ring',JSON.stringify({at,mode}));else localStorage.removeItem('damascus.ring');save.setAttribute('aria-pressed',String(mark))}
  catch{mark=false;$('status').textContent='Local storage unavailable';$('status').hidden=false}
 });save.setAttribute('aria-pressed',String(mark))
 const opts=titles.map((s,i)=>control(s,1412,228+i*110,462,94,()=>{mode=i;at=x0(mode);playing=true;turn=0;tilt=0;zoom=1}))
 const toggle=()=>{if(at>=x1(mode)-.001)at=x0(mode);playing=!playing}
 const btn=control('Pause',61,948,95,86,toggle)
 const input=control('Scrub recording',304,950,1280,80,null,true)
 control('Change playback speed',1761,959,83,57,()=>{rate=rate===1?2:rate===2?4:1})
 phases.forEach((s,k)=>control('Jump to '+s,1412,643+k*63,462,58,()=>{mode=2;at=policy[k].t;playing=false}).id='phase'+k)
 c.onpointerdown=e=>{drag=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)}
 c.onpointermove=e=>{if(!drag)return;turn+=(e.clientX-drag[0])*.009;tilt=clamp(tilt+(e.clientY-drag[1])*.004,-.18,1.18);drag=[e.clientX,e.clientY]}
 c.onlostpointercapture=c.onpointercancel=c.onpointerup=()=>{drag=null}
 c.onwheel=e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.001),.7,2.7)};c.ondblclick=()=>{turn=tilt=0;zoom=1}
 window.onkeydown=e=>{if(e.target!==document.body)return;if(e.code==='Space'){e.preventDefault();toggle()}if(e.key==='ArrowLeft'||e.key==='ArrowRight'){playing=false;at=clamp(at+(e.key==='ArrowLeft'?-1:1),x0(mode),x1(mode))}}
 let last=performance.now(),key=''
 function loop(now){
  if(playing){at+=clamp((now-last)/1000,0,.1)*rate;if(at>=x1(mode)){at=x1(mode);playing=false}}
  last=now
  const next=[at,playing,mode,turn,tilt,zoom,mark,rate].join()
  if(next!==key){
   key=next;input.value=(at-x0(mode))/(x1(mode)-x0(mode))*1000;input.setAttribute('aria-valuetext',one(at)+' seconds');btn.setAttribute('aria-label',playing?'Pause':'Play')
   opts.forEach((a,i)=>a.setAttribute('aria-pressed',String(i===mode)));phases.forEach((_,k)=>$('phase'+k).hidden=mode!==2)
   draw(mode,at,turn,tilt,zoom)
  }
  requestAnimationFrame(loop)
 }requestAnimationFrame(loop)
}
async function main(){
 logo.src=symbol
 const fonts=[new FontFace('Manrope','url('+word+')',{weight:'200 800'}),new FontFace('Mono','url('+mono+')',{weight:'200 800'})]
 fonts.forEach(f=>document.fonts.add(f))
 ;[bot]=await Promise.all([loadSO101(new AbortController().signal),...fonts.map(f=>f.load()),logo.decode()])
 initWorld();$('status').hidden=true
 if(__RECORD__&&location.search.includes('film=')){
   const {capture}=await import('./capture.js')
   await capture(c,(i,t,z,a,m,speed,saved)=>{rate=speed;if(saved&&!mark)sessionStorage.setItem('damascus.film',JSON.stringify({mode:i,at:t}));mark=saved;draw(i,t,a,.12,z)})
 }else start()
}
main().catch(e=>{console.error(e);$('status').hidden=false;$('status').textContent='Unable to render 3D replay. '+e.message.slice(0,170)})
