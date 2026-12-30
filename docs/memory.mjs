// Inference is deterministic for a household, turn, voice and question.
export const names = ['cup','letter','cloak','key','comb','needle','spoon']
const split = s => s.toLowerCase().match(/[a-z]+(?:'[a-z]+)*/g) || []
const first = s => s.split(' ')[0]
const cap = s => s[0].toUpperCase()+s.slice(1)
const danger = ['war','blood','exile','fire','faith']
const kin = ['love','marriage','peace','mercy']
const cue = {
 cup:'cup cups breakfast supper table tea drink drank milk water wine pottery chip mug morning',
 letter:'letter letters paper write wrote seal ink hand handwriting unopened envelope page writing',
 cloak:'cloak coat cloth wool cold rain clothes wore wear winter',
 key:'key door house threshold lock gate room home',comb:'comb hair brush braid mirror',
 needle:'needle thread sewing sew repair stitch mend',spoon:'spoon soup bread food hunger ate eat meal'
}
const topics = {
 love:'adore love lover loved loves affection heart',war:'war battle fights fought fight enemy peace',
 marriage:'marriage wedding marry married husband spouse wife wed',faith:'faith religion god worship',
 mercy:'mercy forgive forgave pardon',blood:'blood wound hurt stabbed',exile:'exile left leave fled',
 peace:'truce reconcile reconciled peace',trust:'trust believed believe',doubt:'distrust doubt doubted',
 letter:'write wrote sent letter read',estate:'inheritance inherit inherited family estate land dispute property'
}
const actions={love:'loved',war:'fought',marriage:'married',letter:'wrote to',peace:'made peace with',
  blood:'wounded',mercy:'spared',faith:'differed in faith from',fire:'turned fire against',
  trust:'believed',doubt:'doubted',exile:'went into exile',poor:'inherited very little land',
  secure:'inherited land without a dispute',contested:'inherited disputed land'}
export const labels={cup:'A chipped cup',letter:'A folded letter',cloak:'A wool cloak',
 key:'An iron key',comb:'A wooden comb',needle:'A bent needle',spoon:'A worn spoon'}
const detail={
 cup:['turn the chip away from my mouth','set it by the other place at the table'],
 letter:['put my thumb on the fold','trace the strokes of the handwriting'],
 cloak:['fold the worn side inward','shake the rain from the hem'],
 key:['feel the teeth in my pocket','listen for the bolt in the door'],
 comb:['draw it through my hair','lift a strand from between the teeth'],
 needle:['hold the eye up to the light','pull the thread tight with my teeth'],
 spoon:['run a finger over the worn edge','hear it tap twice against the bowl']
}
function random(seed) {
 let n=2166136261
 for(const c of seed) n=Math.imul(n^c.charCodeAt(0),16777619)
 return ()=>((n=(Math.imul(n,1664525)+1013904223)>>>0)/4294967296)
}
function relates(e,b){return e.actor===b.author?e.target:e.actor}
function describe(e,b){
 const subject=e.actor===b.author?'I':first(e.actor)
 const target=e.target===b.author?'me':first(e.target)
 return subject+' '+actions[e.kind]+(e.actor===e.target?'':' '+target)+'.'
}
export function recall(model,features){
 return 1/(1+Math.exp(-Object.entries(model.weights).reduce((s,[k,w])=>s+w*features[k],model.bias)))
}
// Local simulation adds domestic traces to the fixed historical records.
// Keep house transfers stable across counterfactual timelines.
export function household(data,branch,index,seed){
 const books=data.lives[branch],b=books[index],house=b.author.split(' ')[1]
 const line=books.filter(x=>x.author.endsWith(' '+house)&&x.year<=b.year)
 const objects=names.map(id=>{
  const owners=[],traces=[]
  for(const life of line){
   const rng=random(seed+'|'+life.author+'|'+id)
   if(rng()>.55||id==='letter'){owners.length=0;traces.length=0}
   owners.push(life.author)
   for(let year=life.year-19;year<=life.year;year++){
    if(id!=='letter'&&rng()<.19)traces.push({year,owner:life.author})
   }
   for(const e of life.history){
    if(e.actor===e.target)continue
    const partner=relates(e,life)
    const n=random(seed+life.author+partner+e.year+e.kind)()
    const item=e.kind==='letter'?'letter':e.kind==='marriage'?'cup':
       ['cup','key','comb','needle','spoon','cloak'][Math.floor(n*6)]
    if(id===item)traces.push({year:e.year,owner:life.author,partner,event:e})
   }
  }
  traces.sort((a,c)=>a.year-c.year)
  const mine=traces.filter(t=>t.owner===b.author)
  const shared=mine.filter(t=>t.partner)
  const absent=shared.some(t=>b.history.some(e=>e.kind==='exile'&&e.actor===t.partner))
  const features={shared:Math.min(1,shared.length/4),uses:Math.min(1,mine.length/8),
   conflict:Math.min(1,shared.filter(t=>danger.includes(t.event.kind)).length/2),
   absence:+absent,inheritance:Math.min(1,(owners.length-1)/2),
   recency:mine.length?Math.exp((mine.at(-1).year-b.year)/5):0}
  return {id,owners,traces,mine,shared,features,score:recall(data.weights,features)}
 })
 return objects.sort((a,b)=>b.score-a.score)
}
function matches(tokens,str){return str.split(' ').some(w=>tokens.includes(w))}
const rank=(a,f)=>a.map(x=>[x,f(x)]).sort((a,b)=>b[1]-a[1])[0]?.[0]
function evidence(e,b,terms){
 const other=first(relates(e,b)).toLowerCase()
 const k=['poor','secure','contested'].includes(e.kind)?'estate':e.kind
 return 4*Number(terms.includes(other))+7*Number(matches(terms,topics[k]||k))
}
function memory(b,o,terms,turn){
 const shared=o.shared,notes=[]
 const use=detail[o.id][turn%2]
 const past=o.owners.slice(0,-1)
 if(past.length)notes.push(first(past.at(-1))+' kept this '+o.id+' before me.')
 if(o.mine.length)notes.push('I '+use+'.')
 if(!shared.length){
  notes.push(o.mine.length?'I remember no one else there.':'I cannot place it in my own hands.')
  return notes.join(' ')
 }
 const e=rank(shared,x=>evidence(x.event,b,terms)+Number(kin.includes(x.event.kind))+.01*x.year).event
 const person=relates(e,b)
 const later=b.history.filter(x=>relates(x,b)===person&&x.year>e.year)
 const previous=b.history.filter(x=>relates(x,b)===person&&x.year<e.year)
 const change= later.find(x=>['war','blood','fire'].includes(x.kind))||later.at(-1)||previous.find(x=>kin.includes(x.kind))
 const ordered=[e,change].filter(Boolean).sort((a,c)=>a.year-c.year)
 notes.push(...ordered.map(x=>describe(x,b)))
 if(change && danger.includes(ordered[1].kind)&&kin.includes(ordered[0].kind))
   notes.push('I still '+detail[o.id][(turn+1)%2]+'.')
 return notes.join(' ')
}
function lineScore(data,e,b,l){
 const w=split(l),R=data.reader
 let score=0
 w.forEach((x,i)=>{
   score+=R['kind:'+e.kind+' '+x]||0
   for(const role of ['actor','target']){
    const self=e[role]===b.author
    if(self?!['i','me'].includes(x):first(e[role]).toLowerCase()!==x)continue
    score+=R[role+' '+(i?'later':'first')]||0
    score+=R[role+' '+(self?'self':'other')+' '+x]||0
    score+=R[role+' after '+w[i-1]]||0
    score+=R[role+' before '+w[i+1]]||0
   }
 })
 return score
}
// Compact adaptation of the #102 phrase grammar and sparse reader.
export function compose(data,b,o,prompt,turn){
 const rng=random(b.author+prompt+turn+o.id),pick=a=>a[Math.floor(rng()*a.length)]
 const g=data.grammar,words=split(prompt),used=new Set()
 const relevant=new Set([...words.filter(w=>w.length>3 && !matches([w],'about write poem verse tell some from with make give please have this what')),o.id])
 const candidates=g.imagery.filter(l=>split(l).some(w=>relevant.has(w)))
 const related=b.history.filter(e=>e.actor!==e.target)
 const focus=rank(related,e=>evidence(e,b,words)+3*Number(o.shared.some(t=>t.event===e)))
 const scenes=[...new Set([focus,...o.shared.map(t=>t.event),...related.slice(-2)])].filter(Boolean).slice(0,3)
 scenes.push(b.plan.at(-1))
 return scenes.map((e,n)=>{
  const lex=data.diction[e.kind]||{},variants=[]
  for(let j=0;j<48;j++){
   const [base,a,t,v]=pick(g.patterns),part=base.slice()
   const [verb,prep]=pick(g.verbs[e.kind])
   part[a]=e.actor===b.author?'I':first(e.actor)
   part[v]=verb
   part[t]=[prep,e.target===b.author?'me':e.target===b.recipient?'you':first(e.target)].filter(Boolean).join(' ')
   const [site,marks]=pick(g.layout)
   const fragments=marks.map((m,i)=>i===site?part.join(' '):pick(j%3===1&&candidates.length?candidates:g.imagery))
   const line=cap(fragments.map((f,i)=>f+marks[i]).join(' '))
   const tokens=split(line)
   let score=-4*(fragments.length-new Set(fragments).size)+.55*lineScore(data,e,b,line)+rng()-.22*Math.abs(tokens.length-8)
   for(const w of tokens)score+=.2*Math.log1p(lex[w]||0)+(relevant.has(w)?1.6:0)
   for(const f of fragments)if(used.has(f))score-=4
   variants.push({line,fragments,score})
  }
  const best=rank(variants,x=>x.score)
  best.fragments.forEach(x=>used.add(x))
  return best.line
 }).join('\n')
}
export function reply(data,b,objects,prompt,thread=[],mode='chat'){
 const words=split(prompt),last=thread.at(-1),turn=thread.length
 const explicit=names.find(id=>matches(words,cue[id]))
 const e=rank(b.history,e=>evidence(e,b,words)+e.year*.0001)
 const generic=matches(words,'hello hi hey greetings introduce')||/who are you\b/i.test(prompt)
 const follow=/^(why|how so|what (then|else|happened)|tell me more|and|again|when|what about (it|that))\b/i.test(prompt)
 const related=objects.find(x=>x.shared.some(t=>t.event===e))
 const id=explicit||(follow&&last?.id)||(evidence(e,b,words)>0&&related?.id)||objects[0].id
 const o=objects.find(x=>x.id===id)
 const heirloom=objects.find(obj=>obj.owners.slice(0,-1).some(x=>words.includes(first(x).toLowerCase())))
 let text
 if(mode==='compose'||matches(words,'verse poem sing poetry sonnet compose'))text=compose(data,b,o,prompt,turn)
 else if(/(what did i (say|ask)|repeat my)/i.test(prompt))text=last?'You asked, “'+last.prompt+'”':'This is the first thing you have asked me.'
 else if(/what (?:is|'s) my name|who am i/i.test(prompt)){
  const name=thread.slice().reverse().map(x=>x.prompt.match(/(?:my name is|call me) (\p{L}+)/iu)?.[1]).find(Boolean)
  text=name?'You asked me to call you '+name+'.':'You have not told me your name.'
 }else if(/(?:my name is|call me) (\p{L}+)/iu.test(prompt)){
  const name=prompt.match(/(?:my name is|call me) (\p{L}+)/iu)[1]
  text=name+'. I will remember that here. I am '+b.author+'.'
 }else if(generic)text='I am '+b.author+'. '+memory(b,objects[0],words,turn)
 else if(matches(words,'breakfast ate eat supper meal lunch')){
  const meal=b.estate<6?'Bread and water.':b.dispute?'Bread dipped in milk.':'Oats with honey.'
  const guest=o.shared.find(t=>t.event.kind==='marriage')?.partner||o.shared[0]?.partner
  const lost=guest&&b.history.some(e=>relates(e,b)===guest&&['war','exile','blood'].includes(e.kind))
  text=meal+' '+(guest?'I used to share the '+o.id+' with '+first(guest)+'. ':'')+
     (lost?'I still '+detail[o.id][1]+'.':memory(b,o,words,turn))
 }else if(heirloom&&!explicit) return {text:memory(b,heirloom,words,turn),id:heirloom.id}
 else if(explicit||matches(words,'miss remember memory ordinary important keep kept matter breakfast things objects'))text=memory(b,o,words,turn)
 else if(follow&&last){
  const prior=b.history.find(x=>x.year===last.year)||e
  if(words.includes('why')&&o.shared.length){
   const earliest=o.shared[0]
   const event=earliest.event
   const close=b.history.find(x=>relates(x,b)===earliest.partner&&x.kind==='love')
   const far=b.history.find(x=>relates(x,b)===earliest.partner&&['war','blood','exile'].includes(x.kind))
   const trace=[...new Set([close||event,far||o.shared.at(-1).event])].sort((a,c)=>a.year-c.year)
   text=trace.map(x=>describe(x,b)).join(' ')+' The '+o.id+' is still here.'
   return {text,id,year:event.year}
  }
  const next=b.history.find(x=>x.year>prior.year&&relates(x,b)===relates(prior,b))
  if(next)return {text:'In year '+next.year+', '+describe(next,b),id,year:next.year}
  text=memory(b,o,words,turn)
 }else if(evidence(e,b,words)){
  const person=relates(e,b)
  const pair=b.history.filter(x=>relates(x,b)===person)
  text=describe(e,b)
  const other=pair.find(x=>x!==e&&['war','blood','fire'].includes(x.kind))||pair.find(x=>x!==e&&kin.includes(x.kind))
  if(other)text+=' '+'In year '+other.year+' — '+describe(other,b)
 }else if(words.includes(first(b.recipient).toLowerCase())||matches(words,'child unborn baby daughter')){
  text='I wrote for '+(b.role==='future'?'my unborn child':b.recipient)+'.\n\n'+b.final.slice(-2).join('\n')
 }else text='I cannot place that in my memories. Ask me about '+first(relates(b.history.find(x=>x.actor!==x.target),b))+' or the '+id+'.'
 return {text,id,year:explicit?o.shared.at(-1)?.year:e.year}
}
