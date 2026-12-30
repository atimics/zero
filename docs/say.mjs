// Sparse class model. The planner passes a multiset of grounded concepts.
// No ordered output tokens, stored answers or positional emission rules.
const first=s=>s.split(' ')[0]
const sum=row=>Object.values(row).reduce((n,x)=>n+x,0)
const tables=new WeakMap()
function predictor(data){
 if(tables.has(data))return tables.get(data)
 const rows=new Map()
 for(const source of [data.spoken.ng,data.context])
  for(const [k,row] of Object.entries(source))rows.set(k,[row,sum(row)])
 const cache=new Map()
 function predict(history,c){
  const key=history.join(' ')+'|'+c
  if(cache.has(key))return cache.get(key)
  let p=.00001
  for(let n=0;n<=history.length;n++){
   const rec=rows.get(history.slice(history.length-n).join(' '))
   if(rec){
    const [d,total]=rec
    const a=n===1?30:15
    p=((d[c]||0)+a*p)/(total+a)
   }
  }
  const score=Math.log(p)
  if(cache.size>40000)cache.clear()
  cache.set(key,score)
  return score
 }
 tables.set(data,predict)
 return predict
}
const word=(type,form,prior=0)=>({type,form,prior})
const noun=x=>word('N',x),verb=x=>word('V',x)
const literal=x=>word(x.toLowerCase(),x)
const self=literal('I')
const person=(who,book,subject)=>who===book.author?(subject?self:literal('me')):word(subject?'S':'O',first(who))
const choices=list=>list.map(x=>typeof x==='string'?verb(x):x)

// Beam search over remaining concepts and optional function words, including EOS.
export function realize(data,fact,rng){
 const predict=predictor(data)
 const slots=Object.keys(fact).sort().map(k=>Array.isArray(fact[k])?fact[k]:[fact[k]])
 const n=slots.length
 const optional=[]
 const kinds=slots.map(slot=>slot[0].type)
 if(kinds.includes('N'))optional.push('the','my','a')
 if(kinds.filter(c=>c==='F').length>1)optional.push('and','with')
 let beam=[{h:['^'],score:0,left:(1<<n)-1,seq:[],extra:0}],done=[]
 for(let i=0;i<n+3&&beam.length;i++){
  const next=[]
  for(const path of beam){
   const {h,score,left,seq,extra}=path
   if(!left){
    done.push({seq,score:score+predict(h,'$')})
    continue
   }
   function grow(token,bit){
    const {type,form,prior}=token
    const prev=seq.at(-1)
    // Enforce case binding and singular determiners, regardless of clause order.
    if(type==='N'&&form!=='land'&&!['my','the','a'].includes(h.at(h.at(-1)==='J'?-2:-1)))return
    if(type==='N'&&form==='land'&&seq.includes('a'))return
    if(['O','me'].includes(type)&&fact.relation&&prev!==fact.relation.form)return
    if(type==='J'&&prev==='a'&&/^[aeiou]/.test(form))return
    if(!bit&&kinds.includes('F')&&h.at(-1)!=='F')return
    if(type==='F'&&h.at(-1)==='F')return
    const evidence=data.spoken.words[prev]||{}
    const association=Object.hasOwn(evidence,form)?.28*Math.log1p(evidence[form]):0
    const row=data.spoken.position[type]
    const bin=Math.min(4,Math.round(4*seq.length/n))
    const placement=row?Math.log((1+(row[bin]||0))/(5+sum(row))):0
    const affinity=type==='V'&&kinds.includes('F')?Math.log1p(data.spoken.food[form]||0):0
    // Food is also a noun. Pool estimates for rare food transitions.
    const lm=type==='F'?Math.log(.6*Math.exp(predict(h,type))+.4*Math.exp(predict(h,'N'))):predict(h,type)
    const gain=lm+prior+association+.8*placement+.4*affinity+(rng()-.5)*.8
    next.push({h:h.slice(-2).concat(type),score:score+gain,left:left^bit,
      seq:seq.concat(form),extra:extra+Number(!bit)})
   }
   slots.forEach((slot,j)=>{if(left&(1<<j))for(const tok of slot)grow(tok,1<<j)})
   if(!extra)for(const filler of optional)grow(literal(filler),0)
  }
  beam=next.sort((a,b)=>b.score-a.score).slice(0,44)
 }
 const best=done.sort((a,b)=>b.score-a.score)[0]
 const text=best.seq.join(' ')
 return text[0].toUpperCase()+text.slice(1)+'.'
}

function experience(data,e,b){
 const verbs=data.spoken.events[e.kind]
 const fact={actor:person(e.actor,b,true),action:verbs.map(([v,,n])=>word('V',v,.4*Math.log1p(n)))}
 if(e.actor!==e.target){
  fact.patient=person(e.target,b,false)
  if(verbs[0][1])fact.relation=literal(verbs[0][1])
 }else if(e.kind!=='exile'){
  fact.property=noun('land')
  fact.condition=word('J',e.kind)
 }
 return fact
}
const traits={cup:'chipped',letter:'folded',cloak:'woollen',key:'iron',comb:'wooden',needle:'bent',spoon:'worn'}
export function ingredients(book){
 return book.estate<6?['bread','water']:book.dispute?['bread','milk']:['oats','honey']
}
function meal(b){
 const food=ingredients(b)
 const fact={participant:self,action:choices(['had','took','tasted'])}
 for(const item of food)fact[item]=word('F',item)
 return fact
}
function keepsake(o){
 return {participant:self,thing:noun(o.id),action:choices(['held','kept']),quality:word('J',traits[o.id])}
}

import {partner,key,cues,predict,windows,survival} from './dwell.mjs'

// Bids are independent semantic facts. Direct answers get priority.
// A suppressed event stays private even when another topic touches it.
export function speak(data,b,o,e,options,rng){
 const {askMeal,follow,previous,explicit,matched,greeting,heir,priorName,echo,identity,recipient,thread}=options
 const model=data.dwell
 const groups=windows(b)
 const scored=b.history.map((event,index)=>{
  const group=groups.get(key(b,event))
  const open=predict(model.open,cues(b,group))
  const mention=predict(model.mention,cues(b,group,event))
  return {event,index,open,mention,worth:open*mention}
 })
 const seen=new Set(thread.slice(-4).flatMap(t=>t.voiced||[]))
 const pool=[]
 function bid(id,fact,score,event=null,direct=false){
  if(!direct&&seen.has(id))return
  pool.push({id,fact,score,event,direct})
 }
 const owner=o.owners.at(-2)
 const domestic=askMeal||explicit||heir
 const focus=follow&&previous?b.history[previous.focus]:matched&&!domestic?e:null
 const anchor=scored.filter(r=>o.shared.some(t=>t.event===r.event))
    .sort((a,b)=>b.worth-a.worth)[0]
 const origin=focus||(domestic?anchor?.event:null)
 const other=origin&&partner(b,origin)
 if(echo)bid('echo',{speaker:literal('you'),action:verb('said'),message:word('O','“'+echo+'”')},1,null,true)
 else if(identity){
  if(priorName)bid('visitor',{speaker:self,action:verb('remember'),listener:word('O',priorName)},1,null,true)
 }else if(recipient)bid('recipient',{speaker:self,action:verb('remember'),who:b.role==='future'?noun('child'):word('O',first(b.recipient))},1,null,true)
 else if(greeting)bid('intro',{speaker:self,action:verb('am'),person:word('O',b.author)},1,null,true)
 else if(domestic||focus||follow&&previous){
  if(askMeal)bid('food',meal(b),1,null,true)
  if(domestic||follow&&previous?.id===o.id&&previous?.domestic){
   if(owner)bid('owner:'+o.id,{speaker:word('S',first(owner)),action:verb('kept'),object:noun(o.id)},o.score*.82)
   if(o.mine.length)bid('object:'+o.id,keepsake(o),o.score)
   if(anchor&&anchor.open>=.5){
    bid('shared:'+o.id,{actor:self,action:verb('shared'),object:noun(o.id),
     partner:word('O',first(partner(b,anchor.event))),relation:literal('with')},
     Math.sqrt(o.score*anchor.open),anchor.event)
   }
  }
  const directEntry=scored.find(r=>r.event===focus)
  const disclosed=directEntry&&directEntry.open>=.5&&directEntry.mention>=.5
  // Memories of someone else need a live conversational link to that person.
  if(follow||domestic||disclosed)for(const r of scored){
   const {event,index,open,mention,worth}=r
   if(!origin||partner(b,event)!==other||open<.5||mention<.5)continue
   if(follow&&focus&&event.year<=focus.year)continue
   const direct=event===focus&&!follow
   const distance=Math.abs(event.year-origin.year)
   const proximity=(domestic ? .72 : 1)/(1+distance/20)
   bid('event:'+index,experience(data,event,b),worth*proximity,event,direct)
  }
 }
 pool.sort((a,b)=>Number(b.direct)-Number(a.direct)||b.score-a.score)
 const lines=[],voiced=[]
 let last=origin,remaining=1
 for(const item of pool){
  if(domestic&&item.id.startsWith('event:')&&!voiced.includes('shared:'+o.id))continue
  if(!item.direct){
   if(!lines.length&&item.score<.5)break
   if(lines.length){
    // Conditional probability of surviving the words already spoken.
    const tail=survival(model.length,lines.join(' '))
    if(rng()>=tail/remaining*Math.sqrt(item.score))break
    remaining=tail
   }
  }
  lines.push(realize(data,item.fact,rng))
  voiced.push(item.id)
  if(item.event)last=item.event
 }
 return {text:lines.join(' '),silent:!lines.length,domestic:!!domestic,voiced,id:o.id,focus:b.history.indexOf(last),year:last?.year}
}
