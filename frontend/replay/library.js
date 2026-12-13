import './library.css'
const byId=s=>document.getElementById(s)
const modal=document.createElement('dialog')
modal.id='panel'
modal.setAttribute('aria-labelledby','title')
modal.innerHTML='<button class="dismiss" aria-label="Close panel">×</button><div id="details"></div>'
document.body.appendChild(modal)
modal.querySelector('button').onclick=()=>modal.close()
modal.onclick=e=>{if(e.target===modal)modal.close()}
const menu=document.createElement('nav')
menu.innerHTML='<button id="share">Share replay</button><button id="guide">Build guide</button><button id="request">Request a skill</button>'
byId('player').appendChild(menu)
const get=async p=>{try{return await (await fetch('/api/'+p,{signal:AbortSignal.timeout(18000)})).json()}catch{return {}}}
const header=(tag,title)=>'<small>'+tag+'</small><h1 id="title">'+title+'</h1>'
export function enableLibrary(pause,view){
 const show=html=>{pause();byId('details').innerHTML=html;modal.showModal()}
 byId('guide').onclick=async()=>{
  show(header('SO-101   /   BUILD GUIDE','What do I need?')+
  '<div class="item"><strong>01 · Follower arm</strong><p id="motors">Checking the LeRobot assembly guide with String…</p><small id="fetched"></small></div><div class="item"><strong>02 · Depth camera</strong><p>This build uses an Orbbec Gemini 2 above the workspace. The arm scans a series of poses to align the 3D view.</p></div><div class="item"><strong>03 · Teach a task</strong><p>Guide the calibrated arm by hand or put on PAUL. Save your examples in Studio and inspect the prediction.</p></div><a href="https://huggingface.co/docs/lerobot/so101" target="_blank" rel="noopener">Open the assembly guide ↗</a>')
  const info=await get('hardware')
  if(!byId('motors'))return
  byId('motors').textContent=info.status==='live'?info.count+' × '+info.servo+' motors with '+info.gearing+' gearing.':'Check the assembly guide below for the latest motor list.'
  byId('fetched').textContent=info.status==='live'?'String Web Access · '+new Date(info.time).toLocaleDateString():'Direct guide available'
 }
 byId('request').onclick=async()=>{
  show(header('SKILL LIBRARY   /   REQUESTS','What should the robot do?')+
  '<p>Describe the objects, where they start and how to tell the task is complete.</p><div class="item"><small>EXAMPLE REQUEST</small><p>Stack a loose collar on its peg. Leave the jaws open and clear of the peg.</p></div><p>Tell builders about your hardware and task in the Whop form. Requests are free and do not place an order.</p><span id="requestState" role="status">Checking Whop…</span>')
  const data=await get('request-skill')
  if(!byId('requestState'))return
  if(!data.open||data.link!=='https://whop.com/damascus-facd/damascus-skill-requests'){byId('requestState').textContent='Requests unavailable';return}
  const go=document.createElement('a');go.href=data.link;go.target='_blank';go.rel='noopener';go.textContent='Request on Whop ↗'
  byId('requestState').replaceChildren(go)
  byId('title').textContent=data.headline
 }
 byId('share').onclick=()=>{
  const [index,t,title]=view()
  const url=new URL(location.pathname,location.origin);url.searchParams.set('take',index+1);url.searchParams.set('time',t.toFixed(2))
  show(header('SHARE A REPLAY','Ring on peg')+'<div class="item"><strong id="moment"></strong><p>This link opens the current moment on another device. Explore both examples and all four Instant Policy decisions without a connected arm.</p></div><input id="url" readonly aria-label="Replay link"><button id="copy">Copy replay link</button>')
  byId('moment').textContent=title+' · '+t.toFixed(1)+' seconds';byId('url').value=url.href
  byId('copy').onclick=async()=>{try{await navigator.clipboard.writeText(url.href);byId('copy').textContent='Link copied'}catch{byId('url').select()}}
 }
}
