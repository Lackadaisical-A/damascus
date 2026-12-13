// Only the public LeRobot documentation URL leaves the app.
// A viewer's session, camera frames and skill brief are never sent to String.
const guide='https://huggingface.co/docs/lerobot/so101'
let cached
const read=(value)=>value?.data?.markdown ?? value?.markdown ?? value?.data ?? value
export function checklist(raw){
 const text=String(raw).replace(/[_*]/g,' ').replace(/\s+/g,' ')
 const hit=text.match(/follower arm uses (\d+)\s*[x×]?\s*(STS[- ]?\d+)\s+motors with (1\/\d+) gearing/i)
 if(!hit||!/(SO[ -]?101)/i.test(text)||! /configure the motors/i.test(text))return
 return {count:Number(hit[1]),servo:hit[2],gearing:hit[3]}
}
export default async function hardware(req) {
 const headers={'cache-control':'private, max-age=120','Netlify-CDN-Cache-Control':'public, max-age=21600, durable','Netlify-Vary':'query=none','X-Content-Type-Options':'nosniff'}
 if(req.method!=='GET'||new URL(req.url).search)return new Response(null,{status:400})
 const key=process.env.STRING_API_KEY
 const unavailable=(status)=>Response.json({guide,status},{headers:{'cache-control':'no-store'}})
 if(!key||key==="disabled")return unavailable('manual')
 if(cached&&Date.now()-cached.time<21600000)return Response.json(cached,{headers})
 try{
   const resp=await fetch('https://request.usestring.ai/v1/fetch',{
    method:'POST',headers:{authorization:'Bearer '+key,'content-type':'application/json'},
    body:JSON.stringify({url:guide,format:'markdown',mainContentOnly:true,executeJS:true}),
    signal:AbortSignal.timeout(14000),redirect:'error'})
   if(!resp.ok)return unavailable('retry')
   const source=await resp.text()
   let page=source
   try{page=read(JSON.parse(source))}catch{}
   const info=checklist(page)
   if(!info)return unavailable('retry')
   cached={guide,status:'live',time:Date.now(),...info}
   return Response.json(cached,{headers})
 }catch{return unavailable('retry')}
}
export const config={path:'/api/hardware',rateLimit:{windowLimit:6,windowSize:60,aggregateBy:['ip']}}
