import {household,reply} from '../../docs/memory.mjs'
import {audiences} from '../../docs/say.mjs'
import fs from 'node:fs'
import {pathToFileURL} from 'node:url'
import {resolve} from 'node:path'
const data=Object.fromEntries('lives reader diction grammar weights spoken context dwell links'.split(' ').map(k=>[k,JSON.parse(fs.readFileSync('docs/'+k+'.json'))]))
const before=await import(pathToFileURL(resolve(process.argv[2],'memory.mjs')))
for(const [label,run] of [['105',before.reply],['106',reply]]){
 const metrics={asked:0,hits:0,silent:0,followUps:0,newLater:0,mercy:0,mercyHits:0}
 const misses={}
 for(const [t,books] of data.lives.entries())for(const [i,b] of books.entries()){
  const items=household(data,t,i,1)
  for(const kind of new Set(b.history.map(e=>e.kind))){
   const prompt=['poor','contested','secure'].includes(kind)?'my land':kind
   const turn=run(data,b,items,prompt)
   const hit=turn.voiced.some(id=>id.startsWith('event:')&&b.history[+id.split(':')[1]].kind===kind)
   metrics.asked++
   metrics.hits+=+hit
   metrics.silent+=+turn.silent
   if(kind==='mercy'){metrics.mercy++;metrics.mercyHits+=+hit}
   if(!hit)misses[kind]=(misses[kind]||0)+1
   if(!hit)continue
   const e=b.history[turn.focus]
   const later=b.history.map((x,j)=>x.year>e.year&&[x.actor,x.target].includes(e.actor===b.author?e.target:e.actor)?'event:'+j:null).filter(Boolean)
   if(e.actor===e.target||!later.length)continue
   metrics.followUps++
   const more=run(data,b,items,'What happened next?',[{prompt,...turn}])
   metrics.newLater+=+more.voiced.some(id=>later.includes(id)&&!turn.voiced.includes(id))
  }
 }
 console.log(label,metrics,misses)
}
const neutral={...data,links:Object.fromEntries(Object.keys(data.links).map(k=>[k,{}]))}
const audit={records:0,changedSelection:0,changedWithoutLinks:0}
for(const [t,books] of data.lives.entries())for(const [i,b] of books.entries()){
 const items=household(data,t,i,1)
 const trace=(d,l)=>{
  const h=[]
  for(const prompt of ['What did you have for breakfast?','Why did you keep it?','What happened next?'])
   h.push({prompt,...reply(d,b,items,prompt,h,'chat',l)})
  return JSON.stringify(h.map(x=>[x.voiced,x.focus]))
 }
 const roles=audiences(b)
 const runs=roles.map(l=>trace(data,l))
 audit.records++
 audit.changedSelection+=+(new Set(runs).size>1)
 audit.changedWithoutLinks+=+roles.some((l,j)=>runs[j]!==trace(neutral,l))
}
console.log(audit)
