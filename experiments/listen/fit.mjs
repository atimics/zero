// Learn which physical traces identify a specific event above its base rate.
// Seeds vary object assignments, not the underlying history.
import fs from 'node:fs'
import {household} from '../../docs/memory.mjs'
const data=Object.fromEntries(['lives','weights'].map(k=>[k,JSON.parse(fs.readFileSync('docs/'+k+'.json'))]))
const counts={},base={}
for(const year of [20,45,70]){
 let n=0
 for(const [branch,books] of data.lives.entries())for(const [i,b] of books.entries()){
  if(b.year!==year)continue
  for(let seed=1;seed<=32;seed++)for(const item of household(data,branch,i,seed)){
   const row=counts[item.id]??={}
   for(const {event:{kind}} of item.shared){
    base[kind]=(base[kind]||0)+1
    row[kind]=(row[kind]||0)+1
    n++
   }
  }
 }
 console.log(year,n)
}
const total=row=>Object.values(row).reduce((s,x)=>s+x,0)
const model={}
for(const [id,row] of Object.entries(counts)){
 model[id]={}
 for(const k in base){
  const prior=base[k]/total(base)
  const posterior=((row[k]||0)+32*prior)/(total(row)+32)
  model[id][k]=+Math.log(posterior/prior).toFixed(4)
 }
}
fs.writeFileSync('docs/links.json',JSON.stringify(model)+'\n')
