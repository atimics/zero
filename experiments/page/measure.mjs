import {writePage} from '../../docs/page.mjs'
import {encode} from '../../docs/interior.mjs'
import fs from 'node:fs'
import assert from 'node:assert/strict'
const data=Object.fromEntries('lives spoken context interior prose'.split(' ').map(k=>[k,JSON.parse(fs.readFileSync('docs/'+k+'.json'))]))
const counts=new Map(),words=[]
let controls=0
for(const books of data.lives)for(const b of books){
 const days=encode(b,1,data.interior)
 assert.equal(writePage(data,b,days.map(d=>({...d,lapse:false})),1),null)
 controls++
 const p=writePage(data,b,days,1)
 if(!p)continue
 assert.ok(days[p.t].lapse)
 for(const para of p.paragraphs){
  if(para.section==='company')assert.ok(para.t<p.t&&days[para.t].present&&days[para.t].guest===days[p.t].guest)
  else assert.equal(para.t,p.t)
 }
 words.push(p.text.split(/\s+/).length)
 for(const line of new Set(p.text.split(/\.\s*/).filter(Boolean)))counts.set(line,(counts.get(line)||0)+1)
}
words.sort((a,b)=>a-b)
const hits=[...counts.values()]
console.log({controls,pages:words.length,min:words[0],max:words.at(-1),distinct:hits.length,repeated:hits.filter(x=>x>1).length,common:[...counts].sort((a,b)=>b[1]-a[1]).slice(0,3)})
