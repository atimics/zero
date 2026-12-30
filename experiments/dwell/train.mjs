import fs from 'node:fs'
import {createHash} from 'node:crypto'
import {cues,predict,windows,voice} from '../../docs/dwell.mjs'
const [base,prose]=process.argv.slice(2)
const read=p=>fs.readFileSync(p,'utf8')
const books=JSON.parse(read(base+'/inner-train.json'))
const held=JSON.parse(read(base+'/held102.json'))
const model={mention:{},open:{},length:{self:Array(81).fill(0),other:Array(81).fill(0)}}
function examples(records){
 const rows=[]
 for(const b of records){
  const chosen=e=>b.plan.some(a=>['year','kind','actor','target'].every(k=>a[k]===e[k]))
  for(const events of windows(b).values()){
   rows.push(['open',cues(b,events),+events.some(chosen)])
   for(const e of events)rows.push(['mention',cues(b,events,e),+chosen(e)])
  }
 }
 return rows
}
const quotes=[]
for(const [,id,sha] of read('experiments/say/train.py').matchAll(/_(\d+)':'([a-f0-9]{40})'/g)){
 const raw=fs.readFileSync(prose+'/'+id+'.txt')
 const hash=createHash('sha1').update('blob '+raw.length+'\0').update(raw).digest('hex')
 if(hash!==sha)throw Error(id)
 const body=raw.toString().split('*** START OF THIS PROJECT GUTENBERG EBOOK')[1].split(/\*\*\* END OF|End of the Project Gutenberg EBook/i)[0]
 for(const block of body.replace(/\r/g,'').replace(/[“”]/g,'"').split(/\n\s*\n/)){
  for(const [,q] of block.matchAll(/"([^"]+)"/g)){
   const n=q.match(/[a-z]+(?:'[a-z]+)*/gi)?.length
   if(n&&/[.!?]\s*$/.test(q))quotes.push([voice(q),n])
  }
 }
}
if(!quotes.length||books.length!==1024||held.some(b=>b.seed<65))throw Error('inputs')
const stats=[]
for(const [g,year] of [20,45,70,95].entries()){
 const cohort=books.filter(b=>b.year===year)
 const rows=examples(cohort)
 for(let epoch=0;epoch<12;epoch++)for(const [kind,x,y] of rows){
  const w=model[kind],err=y-predict(w,x)
  for(const k in x)w[k]=(w[k]||0)*.99998+.045*err*x[k]
 }
 let turns=0
 for(let j=g;j<quotes.length;j+=4){
  const [v,n]=quotes[j]
  for(let k=0;k<Math.min(n,81);k++)model.length[v][k]++
  turns++
 }
 stats.push({year,writers:cohort.length,turns,events:rows.filter(r=>r[0]==='mention').length,
  windows:rows.filter(r=>r[0]==='open').length,omitted:rows.filter(r=>r[0]==='open'&&!r[2]).length})
}
const metrics={}
for(const k of ['open','mention']){
 const train=examples(books).filter(r=>r[0]===k)
 const prior=train.reduce((s,r)=>s+r[2],0)/train.length
 const rows=examples(held).filter(r=>r[0]===k)
 const loss=f=>rows.reduce((s,[,x,y])=>s+(f(x)-y)**2,0)/rows.length
 metrics[k]={held:rows.length,priorBrier:loss(()=>prior),modelBrier:loss(x=>predict(model[k],x))}
}
fs.writeFileSync('docs/dwell.json',JSON.stringify(model)+'\n')
console.log(JSON.stringify({stats,metrics},null,2))
