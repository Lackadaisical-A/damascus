import {test} from 'vitest'
import assert from 'node:assert/strict'
import hardware,{checklist} from './functions/hardware.mjs'
import request,{publicListing} from './functions/request-skill.mjs'

test('reads the guide only when the assembly context matches',()=>{
 const guide='SO-101 follower arm uses **6x STS3215 motors with 1/345 gearing**. Configure the motors.'
 assert.deepEqual(checklist(guide),{count:6,servo:'STS3215',gearing:'1/345'})
 assert.equal(checklist('unrelated product'),undefined)
})
test('only the intended published product can open the Whop form',()=>{
 const shop={id:'biz_mcZYPD1mqVrzOc',route:'damascus-facd'}
 const p={id:'prod_MxMlO1a47rBen',route:'damascus-skill-requests',title:'Damascus Skill Requests',visibility:'visible',company:shop,owner_user:{id:'private'}}
 const result=publicListing(p)
 assert.equal(result.open,true)
 assert.equal(result.link,'https://whop.com/damascus-facd/damascus-skill-requests')
 assert.equal('owner_user' in result,false)
 for(const other of [{title:'Other'},{visibility:'hidden'},{company:null},{default_variant:{initial_price:{amount:5}}}]){
  assert.equal(publicListing({...p,...other}).open,false)
 }
})
test('neither service accepts arbitrary targets or writes',async()=>{
 for(const handler of [request,hardware]){
   for(const req of [new Request('https://example.org/?url=x'),new Request('https://example.org/',{method:'POST'})]){
     assert.equal((await handler(req)).status,400)
   }
 }
})
