// Development-only, deterministic 24 fps export. Vite omits this module in production.
function shot(t){
 if(t<6)return [0,3.7+t*1.7,1.16+.07*t,.12-.15*t,0,1.7,false]
 if(t<14)return [1,2.8+(t-6)*1.5,1.25+.056*(t-6),-.32-.055*(t-6),0,1.5,false]
 if(t<31){const u=(t-14)/17;return [2,7.4+u*41.5,1.04+.46*Math.sin(u*3.14159),.18-.78*u,0,2.4,false]}
 if(t<40)return [2,39.906+t-31,1.45-.056*(t-31),-.63+.075*(t-31),0,1,t>=35]
 if(t<48)return [2,15+(t-40)*2,2.36,-.72+.05*(t-40),0,2,false]
 return [2,39.9+(t-48),2.2,.15-.08*(t-48),0,1,true]
}
export async function capture(canvas,render){
 const test=new URLSearchParams(location.search).get('film')==='test'
 const subset=[0,2.5,4,10.7,14.15,19.9,26.6,30.8,36.5,42.4,51.5]
 const offset=Number(new URLSearchParams(location.search).get('start')||0)
 const pending=new Set()
 for(let i=offset;i<(test?subset.length:57*24);i++){
   render(...shot(test?subset[i]:i/24))
   const name=(test?'test':'reel')+'/'+String(i).padStart(4,'0')+'.jpg'
   const job=new Promise(ok=>canvas.toBlob(ok,'image/jpeg',.964)).then(async b=>{
    const response=await fetch('/local-export/'+name,{method:'POST',body:b})
    if(!response.ok)throw Error('Capture failed '+response.status)
   })
   pending.add(job);job.then(()=>pending.delete(job))
   if(pending.size>3)await Promise.race(pending)
   document.title='Damascus export '+i
 }
 await Promise.all(pending)
 document.title='Damascus export complete'
}
