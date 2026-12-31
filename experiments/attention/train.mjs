import {mornings} from '../../docs/interior.mjs'
import {calendar,features,probability,forecast} from '../../docs/routines.mjs'
import {stream} from '../../docs/table.mjs'
import fs from 'node:fs'
const lives=JSON.parse(fs.readFileSync('docs/lives.json'))
const rand=stream('109-fit')
function *batches(start,end){
 for(let seed=start;seed<=end;seed++)for(const books of lives)for(const b of books){
  const rows=[...calendar(b,mornings(b,seed),seed)]
  for(let t=12;t<rows.length-6;t+=3){
   const batch=[]
   for(const r of rows[t])if(r.broken){
    let count=0
    for(let j=1;j<=6;j++){
     const p=rows[t+j][r.id]
     if(p.guest!==r.guest)break
     count+=+p.broken
    }
    batch.push({x:r.x,id:r.id,count})
   }
   if(batch.length)yield batch
  }
 }
}
const train=[...batches(2,13)].flat()
function shuffle(a){
 for(let i=a.length-1;i>0;i--){
  const j=Math.floor(rand()*(i+1))
  ;[a[i],a[j]]=[a[j],a[i]]
 }
 return a
}
function fit(shuffled){
 const once=features.map(()=>0),often=features.map(()=>0)
 const rows=train.map(({x,count})=>({x,count}))
 if(shuffled){
  const labels=shuffle(rows.map(r=>r.count))
  rows.forEach((r,i)=>r.count=labels[i])
 }
 for(let epoch=0;epoch<7;epoch++)for(const {x,count} of shuffle(rows)){
  for(const w of [once,often]){
   const err=(count>=(w===once?1:3)?1:0)-probability(w,x)
   for(let j=0;j<x.length;j++)w[j]+=.035/(1+epoch)*(err*x[j]-.0002*w[j])
  }
 }
 return {once,often}
}
const model=fit(false),nullModel=fit(true)
const metrics={}
for(const k of ['model','recent','utensil','shuffled'])metrics[k]={hits:0,tied:0,returns:0}
let n=0,ties=0,events=0,loss=0,control=0
for(const batch of batches(14,17)){
 for(const r of batch){
  const p=forecast(model,r)
  events++
  loss+=(p.often-Number(r.count>=3))**2
  control+=(forecast(nullModel,r).often-Number(r.count>=3))**2
  r.model=p.score
  r.recent=r.x[3]
  r.utensil=+(r.id===11)
  r.shuffled=forecast(nullModel,r).score
 }
 if(batch.length<2)continue
 n++
 const best=Math.max(...batch.map(r=>r.count))
 ties+=+(batch.filter(r=>r.count===best).length>1)
 for(const [k,m] of Object.entries(metrics)){
  const top=Math.max(...batch.map(r=>r[k]))
  const chosen=batch.filter(r=>r[k]===top)
  m.tied+=+(chosen.length>1)
  for(const r of chosen){
   m.hits+=Number(r.count===best)/chosen.length
   m.returns+=r.count/chosen.length
  }
 }
}
console.error({n,ties,events,loss:loss/events,control:control/events,metrics})
console.log(JSON.stringify({features,examples:train.length,...model},null,2))
