import {encode,sense} from './interior.mjs'
import {speak} from './say.mjs'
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
 love:'adore love lover loved loves affection heart',war:'war battle fights fought fight enemy',
 marriage:'marriage wedding marry married husband spouse wife wed',faith:'faith religion god worship',
 mercy:'mercy forgive forgave forgiven spared spare pardon',blood:'blood wound hurt stabbed',exile:'exile left leave fled',
 fire:'fire burned',peace:'truce reconcile reconciled peace',trust:'trust believed believe',doubt:'distrust doubt doubted',
 letter:'write wrote sent letter read',estate:'poor contested secure inheritance inherit inherited family estate land dispute property'
}
export const labels={cup:'A chipped cup',letter:'A folded letter',cloak:'A wool cloak',
 key:'An iron key',comb:'A wooden comb',needle:'A bent needle',spoon:'A worn spoon'}
function random(seed) {
 let n=2166136261
 for(const c of seed) n=Math.imul(n^c.charCodeAt(0),16777619)
 return ()=>((n=(Math.imul(n,1664525)+1013904223)>>>0)/4294967296)
}
function relates(e,b){return e.actor===b.author?e.target:e.actor}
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
 if(data.interior)objects.find(o=>o.id==='cup').days=encode(b,seed,data.interior)
 return objects.sort((a,b)=>b.score-a.score)
}
function matches(tokens,str){return str.split(' ').some(w=>tokens.includes(w))}
const rank=(a,f)=>a.map(x=>[x,f(x)]).sort((a,b)=>b[1]-a[1])[0]?.[0]
function evidence(e,b,terms){
 const other=first(relates(e,b)).toLowerCase()
 const k=['poor','secure','contested'].includes(e.kind)?'estate':e.kind
 return 4*Number(terms.includes(other))+7*Number(matches(terms,topics[k]||k))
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
export function reply(data,b,objects,prompt,thread=[],mode='chat',listener='visitor'){
 const words=split(prompt),last=thread.at(-1),turn=thread.length
 const channel=sense(words,last)
 const explicit=channel||words.includes('breakfast')?'cup':names.find(id=>matches(words,cue[id]))
 const addressed=!['visitor','child'].includes(listener)&&matches(words,'me us our we')
 const named=b.history.map(x=>relates(x,b)).find(person=>person!==b.author&&words.includes(first(person).toLowerCase()))|| (addressed&&matches(words,'us we our love loved hate married marry trust fight fought forgive')?listener:null)|| (channel==='place'&&words.includes('i')&&!['child','visitor'].includes(listener)?listener:null)
 const subject=channel?null:Object.keys(topics).find(k=>matches(words,topics[k]))
 const candidates=b.history.filter(x=>(!named||relates(x,b)===named)&&
    (!subject||(subject==='estate'?['secure','contested','poor'].includes(x.kind):x.kind===subject)))
 const e=rank(candidates,x=>evidence(x,b,words)+x.year*.0001)||b.history.at(-1)
 const generic=matches(words,'hello hi hey greetings introduce')||/who are you\b/i.test(prompt)
 const follow=!!last&&!named&&!subject&&!explicit&&/^(why|who|how|then|what about|did|where|go on|what (then|else|happened)|tell me more|and|again|when)\b/i.test(prompt)
 const related=objects.find(x=>x.shared.some(t=>t.event===e))
 const id=explicit||(follow&&last?.id)||(evidence(e,b,words)>0&&related?.id)||objects[0].id
 const o=objects.find(x=>x.id===id)
 const heirloom=objects.find(obj=>obj.owners.slice(0,-1).some(x=>words.includes(first(x).toLowerCase())))
 if(mode==='compose'||matches(words,'verse poem sing poetry sonnet compose'))
   return {text:compose(data,b,o,prompt,turn),id,year:e.year}
 const identify=/(?:my name is|call me) (\p{L}+)/iu
 const priorName=[{prompt},...thread.slice().reverse()].map(x=>x.prompt.match(identify)?.[1]).find(Boolean)
 const identity=identify.test(prompt)||/what(?: is|'s) my name|who am i/i.test(prompt)
 const echo=/(what did i (say|ask)|repeat my)/i.test(prompt)&&last?.prompt
 const askMeal=matches(words,'breakfast ate eat supper meal lunch')
 const matched=!!(subject||named)&&candidates.length>0
 const target=explicit||matched||follow?o:heirloom||o
 const about=!follow&&!subject&&!named&&(explicit||
    matches(words,'miss remember memory ordinary important keep kept matter things objects'))
 const recipient=!matched&&!explicit&&(words.includes(first(b.recipient).toLowerCase())||matches(words,'child unborn baby daughter'))
 return speak(data,b,target,e,{channel,listener,named,subject,words,askMeal,thread,follow,previous:last,explicit:about,matched,greeting:generic,
   heir:heirloom&&!subject&&!matched&&!follow,priorName,echo,identity,recipient},
   random(JSON.stringify([b.author,b.year,turn,prompt.toLowerCase()])))
}
