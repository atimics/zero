import {household,reply} from '../../docs/memory.mjs'
import fs from 'node:fs'
import assert from 'node:assert/strict'
const data=Object.fromEntries('lives reader diction grammar weights spoken context dwell'.split(' ').map(k=>[k,JSON.parse(fs.readFileSync('docs/'+k+'.json'))]))
const held=JSON.parse(fs.readFileSync(process.argv[2]))
assert.equal(held.length,128)
data.lives=Array.from({length:8},(_,i)=>held.slice(i*16,i*16+16))
const lengths={},known={},unique=new Set()
const flat={...data,dwell:{...data.dwell,length:{self:[1,1],other:[1,1]}}}
let changed=0
for(const [t,group] of data.lives.entries())for(const [i,b] of group.entries()){
 const items=household(data,t,i,1)
 const prompt='What did you have for breakfast?'
 const msg=reply(data,b,items,prompt)
 const n=msg.voiced.length
 lengths[n]=(lengths[n]||0)+1
 unique.add(msg.text)
 changed+=Number(n!==reply(flat,b,items,prompt).voiced.length)
 for(const k of new Set(b.history.map(e=>e.kind))){
  if(!['war','love','faith','trust','doubt','mercy','peace','marriage','blood','exile'].includes(k))continue
  const row=known[k]??={asked:0,silent:0}
  row.asked++
  row.silent+=Number(reply(data,b,items,k).silent)
 }
}
console.log(JSON.stringify({lengths,distinct:unique.size,changedWithoutLength:changed,known},null,2))
