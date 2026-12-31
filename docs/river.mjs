import {stream} from './table.mjs'
import {realize} from './say.mjs'
import {chronicle} from './wyrm.mjs'
import {createPress} from './factions.mjs'

const cap=s=>s[0].toUpperCase()+s.slice(1)
const head=r=>r.subject==='I'?'p':'n'
const fingerprint=c=>JSON.stringify([c.subject,c.verb,c.object])
const rival={goblin:'crown',crown:'goblin',ember:'tide',tide:'ember'}
const dot=(w,x)=>Object.entries(x).reduce((n,[k,v])=>n+(w[k]??0)*v,0)
function features(c,other,patron,shelf){
 const direct=Number(c.witness)
 const support=shelf.filter(w=>w.claims.some(p=>fingerprint(c)===fingerprint(p)))
 const echo=Math.min(1,support.length/2)
 const same=Number(c.side===patron),against=Number(c.side===rival[patron])
 return {bias:1,risk:c.risk,exposure:c.risk**2,direct,conflict:Number(other.length>0),
  contradicted:Number(other.some(p=>p.witness)),witnessRisk:direct*c.risk,
  same,against,echo,bannedEcho:Number(support.some(w=>w.forbidden)),
  ['side.'+c.side]:1,['theme.'+c.source]:1,['patron.'+patron+'.'+c.side]:1}
}
// Key the exploration draws to observable content. Rival versions of one
// incident compete for a single slot. No truth field enters the decision.
export function plan(facts,patron,shelf,seed,author,model){
 const choices=facts.map(c=>{
  const rivals=facts.filter(p=>p.id===c.id&&p!==c)
  const x=features(c,rivals,patron,shelf)
  const draw=stream([seed,author,c.id,fingerprint(c),'ink'].join('|'))()
  const noise=-Math.log(-Math.log(Math.max(1e-12,draw)))
  const score=2*c.weight+.38*x.echo+noise+Math.max(-4,Math.min(4,14*dot(model,x)))
  return {c,score,x}
 })
 const selected=[],used=new Set()
 const capacity=12+Math.floor(4*stream([seed,author,'paper'].join('|'))())
 for(const item of choices.sort((a,b)=>b.score-a.score)){
  if(used.has(item.c.id))continue
  selected.push(item)
  used.add(item.c.id)
  if(selected.length===capacity)break
 }
 return selected.sort((a,b)=>a.c.t-b.c.t)
}

// Beam search over a bag of roles. Keep the decoded clauses so an
// intervention never redraws the words of an unrelated observation.
const perception=['observed','saw','recalled','remembered','noticed']
const report=['heard','believe','suppose','thought']
function language(data,c,seed,author,nest){
 const rng=stream([seed,author,c.id,'language'].join('|'))
 function order(subject,verb,object){
  const bag={patient:{type:'O',form:object},actor:{type:subject==='I'?'i':'S',form:subject},
   event:{type:'V',form:verb}}
  const line=realize(data,bag,rng).slice(0,-1)
  return line.startsWith(cap(subject)+' ')?subject+line.slice(subject.length):line
 }
 let words=order(c.subject,c.verb,c.object)
 if(nest&&c.subject!=='I'&&rng()<(c.witness?.26:.61)){
  // A subordinate proposition can be a patient in its own right.
  // Link and predicate weights come from the novel corpus.
  const options=(c.witness?perception:report).flatMap(v=>
   Object.entries(data.complements[v]??{}).map(([link,n])=>({v,link,w:Math.sqrt(n)})))
  let point=rng()*options.reduce((s,o)=>s+o.w,0)
  const picked=options.find(o=>(point-=o.w)<0)
  if(picked)return {actor:'I',words:order('I',picked.v,picked.link+' '+words),nested:true}
 }
 return {actor:c.subject,words,nested:false}
}
export function typeset(data,claims,seed,author,shelf){
 const pages=[],m=data.prose
 const style=shelf.reduce((n,p)=>n+(p.text.match(/, /g)??[]).length,0)/Math.max(1,shelf.length)
 let lines=[],prior='^'
 for(let i=0;i<claims.length;){
  const a=claims[i++],b=claims[i]
  const rng=stream([seed,author,a.id,'breath'].join('|'))
  const surface=language(data,a,seed,author,!lines.some(g=>g.some(x=>x.nested)))
  const dist=m.length[prior]
  const total=Object.values(dist).reduce((n,v)=>n+v,0)
  const long=1-(dist[0]+dist[1])/total
  const group=[{c:a,...surface}]
  if(b&&!surface.nested&&b.t-a.t<20&&(b.source===a.source||b.subject===a.subject)&&rng()<long+.05*style){
   const options=m.joins[head(a)+head(b)]
   const ratio=options.and/(options.and+options.but)
   const join=rng()<ratio||a.side===b.side?'and':'but'
   group.push({c:b,...language(data,b,seed,author,false),join})
   i++
  }
  lines.push(group)
  prior=Math.min(5,Math.floor(group.reduce((n,p)=>n+p.words.split(' ').length,0)/6))
  const gap=(claims[i]?.t??Infinity)-claims[i-1].t
  if(gap===Infinity||lines.length>=4||lines.length>=2&&(gap>=18||claims[i]?.source!==a.source&&gap>=10)){
   pages.push(lines)
   lines=[]
   prior='^'
  }
 }
 return pages
}
export function print(pages,skip){
 return pages.map(lines=>lines.map(group=>{
  const [a,b]=group.filter(x=>x.c!==skip)
  if(!a)return ''
  let s=cap(a.words)
  if(b){
   const same=a.actor===b.actor&&b.words.startsWith(b.actor+' ')
   s+=(same?' ':', ')+b.join+' '+(same?b.words.slice(b.actor.length+1):b.words)
  }
  return s+'.'
 }).filter(Boolean).join(' ')).filter(Boolean).join('\n\n')
}

export function publishWorld(data,books,seed,model,{censor=true,training=false,omit=-1}={}){
 const press=createPress(books,seed,{censor}),lives=chronicle(books,seed)
 const works=[]
 for(const [i,book] of books.entries()){
  const {author,year}=book,shelf=press.shelf(i),patron=press.audience(i)
  const selected=i===omit?[]:plan(lives[i],patron,shelf,seed,author,model)
  const claims=selected.map(o=>o.c)
  const pages=typeset(data,claims,seed,author,shelf)
  const text=print(pages)
  const result=press.publish(i,text,claims)
  const decoded=pages.flat(2)
  const evidence=selected.map(({c,x},k)=>{
   const rest=claims.filter(p=>p!==c)
   const alt=press.preview(i,print(pages,c),rest)
   const cost=alt.popularity-result.popularity
   const costly=c.witness&&c.truth&&c.risk>=.6&&cost>1e-9
   return {...c,words:decoded[k].words,cost,costly,banLifted:result.forbidden&&!alt.forbidden,...(training?{x}:{})}
  })
  const read=shelf.map(({id,author,forbidden,via})=>({id,author,forbidden,via}))
  works.push({author,year,patron,text,read,...result,evidence})
 }
 for(const [j,w] of works.entries())w.heirs=works.filter(b=>b.year>w.year&&b.read.some(p=>p.id===j)).length
 return works
}
