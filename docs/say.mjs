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
function keepsake(o,ongoing){
 const f={participant:self,thing:ongoing?word('O','it'):noun(o.id),action:choices(ongoing?['keep','remember']:['held','kept'])}
 if(ongoing)f.aspect=literal('still')
 else f.quality=word('J',traits[o.id])
 return f
}

// Learn which episodes tend to follow the anchor, allowing gaps in a life.
function continuation(data,b,anchor,partner){
 let frontier={[anchor.kind]:1}
 const scores={}
 for(let i=0;i<4;i++){
  const next={}
  for(const [a,mass] of Object.entries(frontier)){
   const row=data.spoken.transitions[a]||{}
   for(const [k,n] of Object.entries(row)){
    next[k]=(next[k]||0)+mass*n/sum(row)
    scores[k]=(scores[k]||0)+mass*n/sum(row)
   }
  }
  frontier=next
 }
 const candidates=b.history.filter(x=>x.year>anchor.year&&(x.actor===partner||x.target===partner))
 const score=x=>(scores[x.kind]||0)*(1+4*Number(['war','exile','blood','mercy'].includes(x.kind)))
 return candidates.filter(score).sort((a,b)=>score(b)-score(a))[0]
}

export function speak(data,b,o,e,options,rng){
 const {askMeal,follow,previous,explicit,matched,greeting,heir,priorName,echo,identity,recipient}=options
 const facts=[]
 const add=f=>facts.push(f)
 const anchor=o.shared.find(t=>t.event.kind==='marriage')||o.shared[0]
 const guest=anchor?.partner
 const conflict=guest&&b.history.find(x=>(x.actor===guest||x.target===guest)&&['war','exile','blood'].includes(x.kind))
 const owner=o.owners.at(-2)
 if(echo)add({speaker:literal('you'),action:verb('said'),message:word('O','“'+echo+'”')})
 else if(identity&&priorName)add({speaker:self,action:verb('remember'),listener:word('O',priorName)})
 else if(recipient)add({speaker:self,action:verb('remember'),who:b.role==='future'?noun('child'):word('O',first(b.recipient))})
 else if(askMeal||explicit||greeting||heir){
  if(askMeal)add(meal(b))
  if(greeting)add({speaker:self,action:verb('am'),person:word('O',b.author)})
  if(owner&&!askMeal)add({speaker:word('S',first(owner)),action:verb('kept'),object:noun(o.id)})
  if(guest){
   const shared={actor:self,action:verb('shared'),object:noun(o.id),partner:word('O',first(guest)),relation:literal('with')}
   add(shared)
   e=continuation(data,b,anchor.event,guest)||anchor.event
   if(e!==anchor.event)add(experience(data,e,b))
  }
  if(o.mine.length||owner)add(keepsake(o,Boolean(conflict||owner)&&Boolean(guest||!askMeal)))
  if(!guest&&!o.mine.length&&!owner)add({speaker:self,action:verb('forgot'),item:noun(o.id)})
 }else if(follow&&previous){
  const recent=b.history.find(x=>x.year===previous.year)||e
  const person=recent.actor===b.author?recent.target:recent.actor
  const next=continuation(data,b,recent,person)
  e=next||conflict||recent
  add(experience(data,e,b))
  if(o.mine.length)add(keepsake(o,true))
 }else if(matched){
  const other=e.actor===b.author?e.target:e.actor
  const contrast=other!==b.author&&b.history.find(x=>x!==e&&x.actor!==x.target&&(x.actor===other||x.target===other)&&
    ['love','war','blood','mercy'].includes(x.kind))
  const events=contrast?[e,contrast].sort((a,c)=>a.year-c.year):[e]
  for(const event of events)add(experience(data,event,b))
 }else{
  add({participant:self,action:verb('forget'),object:word('O','it')})
  if(o.mine.length)add(keepsake(o,false))
 }
 return {text:facts.map(f=>realize(data,f,rng)).join(' '),id:o.id,year:e.year}
}
