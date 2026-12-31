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
const person=(who,book,subject)=>who===book.author?(subject?self:literal('me')):word(subject?'S':'O',who===book.listener?'you':first(who))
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
    const {type,form,prior=0}=token
    const prev=seq.at(-1)
    // Enforce case binding and singular determiners, regardless of clause order.
    if(type==='J'&&fact.quality&&!['the','my','a'].includes(prev))return
    if(fact.quality&&type==='N'&&h.at(-1)!=='J')return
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
import {ingredients,retrieve,association} from './interior.mjs'
export {ingredients}
// Nominal phrases carry grammatical case. The same decoder orders the
// participants, predicates, properties and relations for every speaker.
const nominal=(type,head,det='the',modifier)=>word(type,[det,modifier,head].filter(Boolean).join(' '))
const body=(part,det='my')=>nominal('O',part,det)
function sensory(b,d,k){
 const state=(actor,property,action='was')=>({actor,property:word('J',property),action:verb(action)})
 const atTable=()=>({actor:person(d.guest,b,true),action:verb('sat'),
   relation:literal('by'),location:nominal('O',d.place)})
 if(k==='taste')return state(nominal('S',d.dish==='oats'?'honey':d.dish),d.taste,'tasted')
 if(k==='texture')return state(nominal('S',d.dish==='oats'?'oats':'bread'),d.texture,d.dish==='oats'?'were':'was')
 if(k==='thermal'){
  const actor=nominal('S',d.dish)
  return state(actor,d.thermal,d.dish==='oats'?'were':d.dish==='milk'&&d.degrees<32?'grew':'was')
 }
 if(k==='place'&&d.present)return atTable()
 if(k==='touch'){
  if(d.touch==='caught')return {actor:nominal('S','chip'),action:choices(['caught','scratched']),patient:body('lip')}
  if(d.touch==='turned')return {actor:self,action:verb('found'),object:nominal('O','edge','the','smooth')}
  return state(nominal('S','rim'),'smooth','felt')
 }
 if(k==='habit'||k==='place'){
  if(d.lapse)return {actor:self,action:verb('set'),object:nominal('O','place','a','second')}
  if(d.present)return atTable()
  return state(self,'alone','ate')
 }
 if(d.feeling==='waiting')return {actor:self,action:verb('waited'),relation:literal('for'),who:person(d.guest,b,false)}
 if(d.feeling==='pain')return {actor:nominal('S','lip','my'),action:choices(['stung','hurt'])}
 if(d.feeling==='longing')return {actor:self,action:verb('missed'),who:person(d.guest,b,false)}
 return state(self,{comfort:'safe',unease:'uneasy',quiet:'calm'}[d.feeling],'felt')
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

// A listener is a viewpoint inside the simulation, never an identity inferred from chat.
export function audiences(b){
 return ['visitor','child',...new Set(b.history.map(e=>partner(b,e)).filter(p=>p!==b.author))]
}
function possession(o){
 const f=keepsake(o)
 if(o.mine.length>2){
  f.action=choices(o.id==='letter'?['keep','read']:['use','keep'])

 }
 return f
}
const personal=new Set(['love','marriage','letter','mercy','trust'])
export function speak(data,book,o,e,options,rng){
 const {askMeal,follow,previous,explicit,matched,greeting,heir,priorName,echo,identity,recipient,thread,subject,named,words}=options
 const listener=audiences(book).includes(options.listener)?options.listener:'visitor'
 const b={...book,listener}
 const child=listener==='child'
 const groups=windows(b)
 const seen=new Set(thread.slice(-6).flatMap(t=>t.voiced||[]))
 const scored=b.history.map((event,index)=>{
  const group=groups.get(key(b,event))
  const open=predict(data.dwell.open,cues(b,group))
  const mention=predict(data.dwell.mention,cues(b,group,event))
  const together=partner(b,event)===listener
  const attached=o.shared.some(t=>t.event===event)
  const link=attached?1/(1+Math.exp(-(data.links[o.id][event.kind]||0))):0
  const worth=Math.sqrt(open*mention)
  return {event,index,open,mention,worth,link,together,attached}
 })
 const {channel}=options
 const pool=[]
 function remember(d,k,score,direct=false){
  if(!d)return
  const id='sense:'+k+':'+d.t
  if(!direct&&seen.has(id))return
  const link=d.present&&k==='place'?b.history[d.origin]:null
  pool.push({id,fact:sensory(b,d,k),score,event:link,direct,morning:d.t,channel:k})
 }
 function bid(id,fact,score,event=null,direct=false){
  if(!direct&&seen.has(id))return
  pool.push({id,fact,score:Math.min(1,score),event,direct})
 }
 function tell(r,score,direct=false){
  bid('event:'+r.index,experience(data,r.event,b),score,r.event,direct)
 }
 const why=words.includes('why'),next=words.some(w=>['then','next','after','afterwards'].includes(w))
 const prior=follow&&!previous.silent?scored[previous.focus]:null
 const domestic=!!(askMeal||explicit||heir||(follow&&previous.domestic&&!previous.silent))
 const anchor=scored.filter(x=>x.attached).sort((a,b)=>
   (b.link+.25*b.worth+.4*b.together)-(a.link+.25*a.worth+.4*a.together))[0]
 const owner=o.owners.at(-2)
 const direct=matched&&scored.find(x=>x.event===e)
 if(echo)bid('echo',{speaker:literal('you'),action:verb('said'),message:word('O','“'+echo+'”')},1,null,true)
 else if(identity){
  if(priorName)bid('visitor',{speaker:self,action:verb('remember'),listener:word('O',priorName)},1,null,true)
 }else if(recipient)bid('recipient',{speaker:self,action:verb('remember'),who:b.role==='future'?noun('child'):word('O',first(b.recipient))},1,null,true)
 else if(greeting)bid('intro',{speaker:self,action:verb('am'),person:word('O',b.author)},1,null,true)
 else if(channel&&o.days){
  const d=retrieve(o.days,channel,named,previous,words,listener)
  remember(d,channel,1,true)
 }else if(direct&&!askMeal){
  // A question is evidence that the listener wants this specific fact.
  // Manuscript omission alone is weak evidence for declining a direct question.
  const relevant=subject?direct:scored.filter(r=>partner(b,r.event)===named)
   .sort((a,b)=>Number(personal.has(b.event.kind))-Number(personal.has(a.event.kind))||b.worth-a.worth)[0]
  tell(relevant,1,true)
 }else if(prior&&why&&(previous.voiced.includes('shared:'+o.id)||previous.channel==='place')){
  tell(prior,1)
 }else if(prior&&(!domestic||next||!why)){
  const remaining=scored.filter(r=>partner(b,r.event)===partner(b,prior.event)&&!seen.has('event:'+r.index)&&r!==prior)
  const candidates=remaining.filter(r=>why?r.index<prior.index:next?r.event.year>prior.event.year:r.index>prior.index)
  if(why)candidates.reverse()
  const chosen=candidates[0]||(!next&&!why&&remaining.sort((a,b)=>b.worth-a.worth)[0])
  if(chosen)tell(chosen,1)
 }else if(domestic){
  if(askMeal){
   bid('food',meal(b),1,null,true)
   if(o.days){
    const {d,k,value}=association(o.days,listener)
    const weight=child&&owner ? .88 : Math.min(1,.81+.19*value)
    remember(d,k,weight)
   }
  }
  if(o.mine.length&&!next)bid('object:'+o.id,possession(o),.52+.45*o.score)
  if(owner&&!next)bid('owner:'+o.id,{speaker:person(owner,b,true),action:verb('kept'),object:noun(o.id)},child ? .99:o.score*.77)
  if(anchor&&anchor.open>=.25){
   const guest=partner(b,anchor.event)
   const shared={actor:self,action:verb('shared'),object:noun(o.id),partner:person(guest,b,false),relation:literal('with')}
   const weight=.37+.28*anchor.link+.23*anchor.worth
   if(!next&&anchor.mention>=.05)bid('shared:'+o.id,shared,anchor.together||why?1:weight,anchor.event)
   for(const r of scored.filter(x=>x.attached&&partner(b,x.event)===guest)){
    const affinity=.6*r.link+.4*r.worth
    if(r.mention>=.05&&(r.together||child||why||follow||r.worth>=.5))
     tell(r,affinity+(child ? .21 : why ? .19:0))
   }
  }
 }
 pool.sort((a,b)=>Number(b.direct)-Number(a.direct)||b.score-a.score)
 const lines=[],voiced=[]
 let last=null,remaining=1,morning,detail
 for(const item of pool){
  // A single direct question gets a single answer. Additional memories need a link.
  if(!follow&&lines.length&&item.id.startsWith('owner:')&&voiced.includes('object:'+o.id))continue
  if(!item.direct){
   if(!lines.length&&item.score<.5)break
   if(lines.length){
    const tail=survival(data.dwell.length,lines.join(' '))
    const probability=tail/remaining*Math.sqrt(item.score)
    if(rng()>=probability)break
    remaining=tail
   }
  }
  lines.push(realize(data,item.fact,rng))
  voiced.push(item.id)
  if(item.event)last=item.event
  if(item.morning!=null){
   morning=item.morning
   detail=item.channel
   break
  }
  if(item.id==='food'&&o.days)morning=o.days.at(-1).t
  if(follow||item.id.startsWith('event:')||item.id.startsWith('shared:')||item.id.startsWith('owner:'))break
 }
 return {morning,channel:detail,text:lines.join(' '),silent:!lines.length,domestic:domestic&&!!lines.length,voiced,id:o.id,focus:b.history.indexOf(last),year:last?.year}
}
