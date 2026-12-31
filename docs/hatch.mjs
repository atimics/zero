import {cycles} from './nest.mjs'
import {caseFor,decide,correction} from './recant.mjs'
import {plan,publishWorld,typeset,print} from './river.mjs'

// Retain a rescue deposition in every edition so an erratum never cites
// a document that failed to reach print. Other entries compete for space.
function compose(data,seed,author,patron,events,shelf,limit){
 const ranked=plan(events,patron,shelf,seed,author,data.testimony.record)
 const needed=c=>['rescued','withdrew'].includes(c.verb)
 ranked.sort((a,b)=>Number(needed(b.c))-Number(needed(a.c))||b.score-a.score)
 const claims=ranked.slice(0,limit).map(r=>r.c).sort((a,b)=>a.t-b.t)
 return {text:print(typeset(data,claims,seed,author,shelf)),claims}
}
export function edition(data,books,seed){
 const history=cycles(books,seed),archive={}
 const years=history.map(({year,voices,state})=>{
  const texts={}
  for(const [name,claims] of Object.entries(voices)){
   const shelf=archive[name]??=[]
   const work=compose(data,seed,name+year,name,claims,shelf,7)
   shelf.push(work)
   texts[name]=work.text
  }
  return {year,state,texts}
 })
 const works=publishWorld(data,books,seed,data.testimony.record)
 const notices=works.map((w,i)=>{
  const c=caseFor(books,seed,i,w,history)
  const published=decide(data.errata.model,c)
  const text=published?compose(data,seed,w.author,w.patron,correction(c),[],5).text:''
  return {author:w.author,year:w.year,review:c,published,text}
 })
 return {seed,years,notices}
}
