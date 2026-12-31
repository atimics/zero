import {cycles} from './nest.mjs'
import {tongues} from './lexicon.mjs'
import {stream} from './table.mjs'
import {plan,typeset,print} from './river.mjs'
import {realize} from './say.mjs'
import {seal,dispatch} from './courier.mjs'

const words=s=>s.toLowerCase().match(/[a-z]+/g)??[]
const stop=new Set('i my our the a an at to of that for by from in on and'.split(' '))
function affinity(b,facts){
 const tokens=new Set(facts.flatMap(c=>words([c.subject,c.verb,c.object].join(' '))))
 let score=0
 for(const t of tokens)if(!stop.has(t))score+=Math.log1p((b.words[t]??0)*10000/(b.tokens+5000))
 return score
}
// Each physical volume has one keeper. A loan replaces the previous
// keeper after all four readers have written, never during their turn.
function shelves(books,names,seed){
 const deck=books.map(book=>({book,rank:stream([seed,book.id,'shelf'].join('|'))()})).sort((a,b)=>a.rank-b.rank)
 return deck.map(({book},i)=>({book,keeper:names[i%names.length],history:[]}))
}
function emblem(data,b,term,key){
 const local=b.links[term.word]??{},all=b.links['*']
 const weights=Object.entries(all).map(([form,n])=>[form,Math.sqrt(n)+20*(local[form]??0)])
 let draw=stream(key+'|verb')()*weights.reduce((s,p)=>s+p[1],0)
 const form=weights.find(p=>(draw-=p[1])<=0)[0]
 const concrete=['ink','winter'].includes(term.word)?term.word:'the '+term.word
 const rng=stream(key+'|image')
 const reversed=rng()<.35
 const actor=reversed?term.sense:concrete,patient=reversed?concrete:term.sense
 return realize(data,{actor:{type:'S',form:actor},event:{type:"V",form},patient:{type:'O',form:patient}},rng)
}
export function manuscripts(data,books,seed){
 const h=cycles(books,seed),speech=tongues(h,seed)
 const names=Object.keys(h[0].voices).sort()
 const stock=shelves(data.readings,names,seed),shelf=Object.fromEntries(names.map(n=>[n,[]]))
 return h.map(({year,voices},i)=>{
  const out={},outgoing=[]
  for(const name of names){
   const key=[seed,year,name].join('|'),term=speech[i].voices[name]
   const available=stock.filter(v=>v.keeper===name)
   const rank=v=>affinity(v.book,voices[name])+.9*stream(key+'|'+v.book.id)()-v.history.filter(p=>p.reader===name).length
   const volume=available.sort((a,b)=>rank(b)-rank(a))[0],b=volume.book
   const grounded=voices[name].find(c=>c.id===term.id)
   const selected=plan(voices[name],name,shelf[name],seed,key,data.testimony.record)
   for(const r of selected)r.score+=.7*affinity(b,[r.c])
   const rest=selected.filter(r=>r.c!==grounded).sort((a,b)=>b.score-a.score).slice(0,3)
   const claims=[grounded,...rest.map(r=>r.c)].sort((a,b)=>a.t-b.t)
   const body=print(typeset({...data,prose:b.prose},claims,seed,key,shelf[name]))
   const line=emblem(data,b,term,key)
   const paper=seal({year,id:term.id,source:b.id},name,body+'\n\n'+line)
   const margin={reader:name,year,word:term.word,sense:term.sense}
   volume.history.push(margin)
   shelf[name].push({claims,text:paper.text})
   out[name]={paper,term,history:[...volume.history],body,line}
   outgoing.push({name,volume})
  }
  const step=1+Math.floor(stream([seed,year,'route'].join('|'))()*(names.length-1))
  for(const {name,volume} of outgoing){
   const to=names[(names.indexOf(name)+step)%names.length]
   volume.keeper=to
   out[name].paper=dispatch(out[name].paper,to)
   // A marginal copy reaches the next keeper in the following cohort.
   shelf[to].push({text:out[name].paper.text,claims:[voices[name].find(c=>c.id===out[name].term.id)]})
  }
  return {year,voices:out}
 })
}
