import {data} from '../river/input.mjs'
import fs from 'node:fs'
import {cycles} from '../../docs/nest.mjs'
import {caseFor,decide,learn} from '../../docs/recant.mjs'
import {publishWorld} from '../../docs/river.mjs'
const {record}=JSON.parse(fs.readFileSync('docs/testimony.json'))
function samples(start,end){
 const out=[]
 for(let seed=start;seed<=end;seed++)for(const books of data.lives){
  const history=cycles(books,seed)
  const works=publishWorld(data,books,seed,record)
  works.forEach((w,i)=>{
   const c=caseFor(books,seed,i,w,history)
   if(c)out.push(c)
  })
 }
 return out
}
const train=[...samples(2,33),...samples(42,513)],model={}
for(let epoch=0;epoch<5;epoch++)for(const c of train)learn(model,c)
const test=samples(514,769)
function score(cases,policy){
 const selected=cases.filter(policy)
 const sum=k=>+selected.reduce((n,c)=>n+c[k],0).toFixed(4)
 return {published:selected.length,accurate:selected.filter(c=>c.correct).length,cost:sum('cost'),utility:sum('reward')}
}
const stats={training:train.length,trainable:train.filter(c=>c.candidate).length,test:test.length,
 available:score(test,c=>c.candidate),learned:score(test,c=>decide(model,c)),silent:score(test,()=>false)}
console.log(JSON.stringify({model,stats},null,2))
