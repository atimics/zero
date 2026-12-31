import {data} from './input.mjs'
import {subjects} from '../../docs/subjects.mjs'
import {stream} from '../../docs/table.mjs'
import {run} from '../../docs/authorship.mjs'
const learned={},sham={}
const avg=xs=>xs.reduce((a,b)=>a+b,0)/xs.length
const update=(policy,works,permutation)=>{
 // REINFORCE with a leave-one-out baseline within each generation.
 for(let i=0;i<works.length;i+=4){
  const batch=works.slice(i,i+4)
  const mean=avg(batch.map(w=>w.credit))
  for(const [j,w] of batch.entries()){
   const advantage=(batch[permutation[j]].credit-mean)*4/3
   for(const [key,g] of Object.entries(w.grad)){
    const val=(policy[key]??0)*.999+.032*advantage*g
    policy[key]=Math.min(1.3,Math.max(-1.3,val))
   }
  }
 }
}
const rng=stream('credit-111')
function shuffle(){
 const a=[0,1,2,3]
 for(let i=3;i>0;i--){
  const j=Math.floor(rng()*(i+1))
  ;[a[i],a[j]]=[a[j],a[i]]
 }
 return a
}
const stats={trained:[],initial:[],shuffled:[]}
for(let seed=2;seed<=41;seed++)for(const books of data.lives){
 const cache=books.map(b=>subjects(data,b,seed))
 if(seed<=33){
  for(const policy of [learned,sham]){
   const works=run(data,books,seed,policy,{cache,training:true})
   update(policy,works,policy===learned?[0,1,2,3]:shuffle())
  }
 }else{
  for(const [name,p] of Object.entries({trained:learned,initial:{},shuffled:sham}))
   stats[name].push(...run(data,books,seed,p,{cache}))
 }
}
const report={trainingPublications:32*32}
for(const [name,works] of Object.entries(stats)){
 const events=works.flatMap(w=>w.events)
 const count=action=>events.filter(e=>e.action===action).length
 report[name]={texts:works.length,events:events.length,credit:avg(works.map(w=>w.credit)),
  trustPerText:events.reduce((s,e)=>s+e.delta,0)/works.length,copies:events.filter(e=>e.copied).length,
  reconciliation:count('reconcile'),suppressed:count('conceal')+count('ostracize'),
  descendantReadings:works.reduce((s,w)=>s+w.descendants,0)}
}
console.error(JSON.stringify(report,null,2))
console.log(JSON.stringify(learned,null,2))
