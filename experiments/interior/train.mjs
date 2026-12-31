import fs from 'node:fs'
import {mornings,signature,channels,features,probability} from '../../docs/interior.mjs'
const lives=JSON.parse(fs.readFileSync('docs/lives.json'))
const table=Object.fromEntries(channels.map(k=>[k,{}]))
const prior=Object.fromEntries(channels.map(k=>[k,[0,0]]))
const stats=[]
for(const year of [20,45,70,95]){
 const test=year===95,loss={},count={}
 let records=0
 for(let seed=test?33:1;seed<=(test?48:32);seed++)for(const books of lives)for(const b of books){
  if(b.year!==year)continue
  const days=mornings(b,seed)
  records++
  for(let t=12;t+6<days.length;t+=3)for(const k of channels){
   const y=Number(signature(days[t],k)===signature(days[t+6],k))
   const x=features(days,t,k),w=table[k],p=probability(w,x)
   if(test){
    const base=prior[k][0]/prior[k][1]
    const l=loss[k]??={model:0,baseline:0}
    l.model+=(p-y)**2;l.baseline+=(base-y)**2
   }else{
    for(const name in x)w[name]=.99999*(w[name]||0)+.018*(y-p)*x[name]
    prior[k][0]+=y;prior[k][1]++
   }
   count[k]=(count[k]||0)+1
  }
 }
 for(const k in loss)for(const f in loss[k])loss[k][f]/=count[k]
 stats.push({year,records,mornings:records*240,examples:count,loss})
}
fs.writeFileSync('docs/interior.json',JSON.stringify(table)+'\n')
console.log(JSON.stringify(stats,null,2))
