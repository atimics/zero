import {data} from '../river/input.mjs'
import {cycles} from '../../docs/nest.mjs'
import {tongues} from '../../docs/lexicon.mjs'
function evaluate(first){
 const rows=[45,70,95].map(year=>({year,n:0,local:0,pooled:0,changed:0,borrowed:0}))
 for(let seed=first;seed<first+128;seed++)for(const books of data.lives){
  const history=tongues(cycles(books,seed),seed)
  for(const [i,y] of history.slice(1).entries())for(const v of Object.values(y.voices))for(const t of v.lexicon){
   const row=rows[i]
   row.n++;row.local+=+(t.guess===t.sense);row.pooled+=+(t.baseline===t.sense)
   row.changed+=+(t.previous!==t.sense);row.borrowed+=+!!t.borrowed
  }
 }
 const totals={}
 for(const k of Object.keys(rows[0]).slice(1))totals[k]=rows.reduce((s,r)=>s+r[k],0)
 return {first,rows,totals}
}
console.log(JSON.stringify({development:evaluate(2),test:evaluate(1000)},null,2))
