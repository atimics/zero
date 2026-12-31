import {calendar,attend} from '../../docs/routines.mjs'
import {mornings} from '../../docs/interior.mjs'
import fs from 'node:fs'
const [lives,model]=['lives','attention'].map(k=>JSON.parse(fs.readFileSync('docs/'+k+'.json')))
const lengths={page:0,sentence:0,silence:0},objects={}
for(const books of lives)for(const b of books){
 const days=mornings(b,1)
 const rows=[...calendar(b,days,1)]
 for(const day of rows)lengths[attend(model,day)[0]?.depth??'silence']++
 const choice=attend(model,rows.slice(12).flat())[0]
 const name=choice?.item[0]??'none'
 objects[name]=(objects[name]??0)+1
}
let unique=0,hits=0,recent=0
for(let seed=14;seed<=17;seed++)for(const books of lives)for(const b of books){
 const rows=[...calendar(b,mornings(b,seed),seed)]
 for(let t=12;t<rows.length-6;t+=3){
  const pool=attend(model,rows[t])
  if(pool.length<2)continue
  for(const r of pool){
   r.future=0
   for(let dt=1;dt<=6;dt++){
    const p=rows[t+dt][r.id]
    if(p.guest!==r.guest)break
    r.future+=+p.broken
   }
  }
  const max=Math.max(...pool.map(r=>r.future))
  const best=pool.filter(r=>r.future===max)
  if(best.length!==1)continue
  unique++
  hits+=+(pool[0]===best[0])
  const frequency=Math.max(...pool.map(r=>r.x[3]))
  const top=pool.filter(r=>r.x[3]===frequency)
  recent+=Number(top.includes(best[0]))/top.length
 }
}
console.log({lengths,objects,unique,hits,recent})
