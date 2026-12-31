import {data} from './input.mjs'
import {publishWorld} from '../../docs/river.mjs'
import fs from 'node:fs'
const policies=JSON.parse(fs.readFileSync('docs/testimony.json'))
const results={}
for(const [p,model] of Object.entries(policies))for(const censor of [true,false]){
 const works=[]
 for(let seed=34;seed<=41;seed++)for(const books of data.lives)
  works.push(...publishWorld(data,books,seed,model,{censor}))
 const claims=works.flatMap(w=>w.evidence)
 const eligible=claims.filter(c=>c.truth&&c.witness&&c.risk>=.6)
 const costly=eligible.filter(c=>c.costly)
 const sum=(a,f)=>a.reduce((n,v)=>n+f(v),0)
 results[p+(censor?'':'Open')]={
  works:works.length,claims:claims.length,accurate:claims.filter(c=>c.truth).length,
  eligible:eligible.length,costly:costly.length,
  booksWithCost:works.filter(w=>w.evidence.some(c=>c.costly)).length,
  popularity:sum(works,w=>w.popularity)/works.length,
  bans:works.filter(w=>w.forbidden).length,
  smuggled:sum(works,w=>w.underground),
  heirs:sum(works,w=>w.heirs),
  contrabandReadings:sum(works,w=>w.read.filter(b=>b.forbidden).length),
  pivotal:costly.filter(c=>c.banLifted).length
 }
}
console.log(JSON.stringify(results,null,2))
