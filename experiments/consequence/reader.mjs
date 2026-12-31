// A separate text-only reader. Fit on synthetic contrasts from other authors.
// No scoring feedback goes to the writer. Use only training vocabulary.
import {data} from './data.mjs'
import {simulate} from '../../docs/world.mjs'
import {rank} from '../../docs/impact.mjs'
import {writeFolio} from '../../docs/folio.mjs'
import fs from 'node:fs'
const words=text=>text.toLowerCase().match(/[a-z]+/g)??[]
function write(b,seed){
 const world=simulate(b,seed)
 return writeFolio(data,b,world,rank(data.impact,world),seed).text
}
const counts=[new Map(),new Map()],vocab=new Set()
let n=0
for(const b of data.lives[0].slice(4,14))for(let seed=2;seed<=7;seed++)
 for(const [j,kind] of ['contested','secure'].entries()){
  const book={...b,dispute:1-j,history:b.history.map((e,i)=>i?e:{...e,kind})}
  for(const w of words(write(book,seed))){
   counts[j].set(w,(counts[j].get(w)??0)+1)
   vocab.add(w)
  }
  n++
 }
function reader(ignore){
 const dictionaries=counts.map(c=>{
  const keys=[...vocab].filter(w=>!ignore.has(w))
  const total=keys.reduce((s,w)=>s+(c.get(w)??0)+1,0)
  return new Map(keys.map(w=>[w,Math.log(((c.get(w)??0)+1)/total)]))
 })
 return text=>words(text).reduce((s,w)=>s+(dictionaries[0].get(w)??0)-(dictionaries[1].get(w)??0),0)
}
const readers=[reader(new Set()),reader(new Set('milk water bread oats honey cold thick hot warm cool'.split(' ')))]
function compare(pair){
 const [a,b]=pair.map(t=>new Set(t.toLowerCase().split(/\.\s*/).filter(Boolean)))
 return {equal:pair[0]===pair[1],overlap:[...a].filter(w=>b.has(w)).length/new Set([...a,...b]).size,
  guesses:readers.map(fn=>Math.sign(fn(pair[0])-fn(pair[1])))}
}
const first=compare(JSON.parse(fs.readFileSync('experiments/consequence/first110.json')).map(p=>p.text))
const tests=[]
for(let seed=10;seed<=21;seed++)for(const i of [14,15])tests.push(compare(data.lives.map(books=>write(books[i],seed))))
const tally=readers.map((_,j)=>{
 const correct=tests.filter(t=>t.guesses[j]===1).length,ties=tests.filter(t=>!t.guesses[j]).length
 return {correct,ties,accuracy:(correct+ties/2)/tests.length}
})
console.log(JSON.stringify({trainingTexts:n,first,pairs:tests.length,tally,identical:tests.filter(x=>x.equal).length,meanOverlap:tests.reduce((s,t)=>s+t.overlap,0)/tests.length},null,2))
