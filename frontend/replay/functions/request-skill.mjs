// Public Whop product metadata only. No access to members, orders or payments.
const id='prod_MxMlO1a47rBen'
export function publicListing(data) {
 const shop=data?.company??data?.account
 if(data?.id!==id||shop?.id!=='biz_mcZYPD1mqVrzOc'||shop.route!=='damascus-facd'||data.visibility!=='visible'||data.route!=='damascus-skill-requests'||data.title!=='Damascus Skill Requests')return {open:false}
 const offer=data.default_variant
 if(offer&&(Number(offer.initial_price?.amount)!==0||Number(offer.renewal_price?.amount)!==0))return {open:false}
 return {open:true,title:data.title,headline:String(data.headline||'Describe a task for a builder.').slice(0,95),link:'https://whop.com/'+shop.route+'/'+data.route}
}
export default async function status(req) {
 if(req.method!=='GET'||new URL(req.url).search)return new Response(null,{status:400})
 const result=data=>Response.json(data,{headers:{'cache-control':'no-store','X-Content-Type-Options':'nosniff'}})
 try{
  const response=await fetch('https://api.whop.com/api/v1/products/'+id,{headers:{accept:'application/json'},signal:AbortSignal.timeout(6500),redirect:'error'})
  return result(response.ok?publicListing(await response.json()):{open:false})
 }catch{return result({open:false})}
}
export const config={path:'/api/request-skill',rateLimit:{windowLimit:12,windowSize:60,aggregateBy:['ip']}}
