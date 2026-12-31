import {stream} from './table.mjs'
import {number} from './page.mjs'
import {realize} from './say.mjs'
import {subjects} from './subjects.mjs'
import {createSociety} from './circulation.mjs'

const words=s=>s.toLowerCase().match(/[a-z]+/g)??[]
const stop=new Set('the a i my me and to of it was we had her his in'.split(' '))
const content=s=>words(s).filter(w=>!stop.has(w))
const sum=a=>a.reduce((n,x)=>n+x,0)
const draw=(weights,rng)=>{
 let x=rng()*sum(weights)
 for(let i=0;i<weights.length;i++)if((x-=weights[i])<0)return i
 return weights.length-1
}

// Unordered roles. The sparse language model chooses token order by beam
// search using learned class transitions, placement and lexical counts.
function clause(data,r,rng){
 const bag={event:{type:'V',form:r.verb},actor:{type:r.subject==='I'?'i':'S',form:r.subject}}
 if(r.object)bag.patient={type:'O',form:r.object}
 const line=realize(data,bag,rng).slice(0,-1)
 return line.startsWith(r.subject[0].toUpperCase()+r.subject.slice(1))?r.subject+line.slice(r.subject.length):line
}
const head=r=>['I','we','it','you'].includes(r.subject)?'p':'n'
const cap=s=>s[0].toUpperCase()+s.slice(1)

// Sample plausible boundaries using the novel counts and the author's own
// reading. No dialogue examples, quotations or composed clauses are stored.
function render(data,rows,library,rng){
 const m=data.prose
 const counts=library.map(b=>words(b.text).length/(b.text.match(/\./g)?.length||1))
 const breath=counts.length?sum(counts)/counts.length:null
 const paragraphs=[]
 let lines=[],prev='^',i=0,dated=false
 while(i<rows.length){
  const r=rows[i++],next=rows[i]
  let line=clause(data,r,rng)
  const gapBefore=i<2||rows[i-2].from?0:r.t-rows[i-2].t
  const months='January February March April May June July August September October November December'.split(' ')
  if(!r.from&&!dated&&(gapBefore>=36||(!lines.length&&rng()<.28))){
   dated=true
   const modifier=gapBefore>=24?number(Math.floor(gapBefore/12))+' years later':'in '+months[r.t%12]
   const pos=m.starts['^']
   line=rng()<pos.l/(pos.l+pos.p)?modifier+', '+line:line+' '+modifier
  }
  line=cap(line)
  if(next&&next.t-r.t<9&&!next.from&&!r.from&&(next.source===r.source||r.t===next.t)){
   const dist=m.length[prev]
   const target=draw(Array.from({length:6},(_,k)=>dist[k]??0),rng)*6+3
   const space=breath===null?target:.6*target+.4*breath
   const joins=m.joins[head(r)+head(next)]
   const options=Object.keys(joins).filter(k=>(k==='and'||k==='but'&&['avoided','missed','lost','fought'].includes(next.verb))||k==='while'&&next.t===r.t)
   if(options.length&&space>=words(line).length+3&&rng()<.64){
    const join=options[draw(options.map(k=>joins[k]),rng)]
    // A shared, singular referent can be pronominalized within a join.
    const coRef=r.object.startsWith('the ')&&next.object===r.object&&next.source===r.source
    const right=clause(data,coRef?{...next,object:'it'}:next,rng)
    const elide=r.subject===next.subject&&right.startsWith(r.subject+' ')
    line+=(elide?' ':', ')+join+' '+(elide?right.slice(r.subject.length+1):right)
    i++
   }
  }
  prev=Math.min(5,Math.floor(words(line).length/6))
  lines.push(line+'.')
  const gap=(rows[i]?.t??Infinity)-rows[i-1].t
  if(gap===Infinity||lines.length>=4||lines.length>=2&&gap>=12){
   paragraphs.push(lines.join(' '))
   lines=[]
   prev='^'
  }
 }
 return paragraphs.join('\n\n')
}
const add=(v,k,x)=>{v[k]=(v[k]??0)+x}
export function compose(data,book,seed,library,facts,policy,training=false){
 const rng=stream([book.author,seed,'manuscript'].join('|'))
 const read=new Set(library.flatMap(b=>content(b.text)))
 // Only credit a predecessor for a subject actually mentioned in the
 // transmitted text. Attribute the reference, never import their sentence.
 const pool=facts.map(r=>{
  const terms=content([r.subject,r.verb,r.object].join(' '))
  const features={'@early':1-r.t/239,'@salience':r.weight,'@personal':+(r.subject==='I'),
   '@echo':Number(terms.some(x=>read.has(x))),'@shared':+(r.subject==='we')}
  for(const w of new Set(terms))add(features,'w.'+w,1)
  const keys=Object.entries(features)
  const logit=2.4*r.weight+sum(keys.map(([k,v])=>v*(policy[k]??0)))+.45*features['@echo']
  return {r,keys,logit}
 })
 const grad={},chosen=[],seen=new Map(),verbs=new Map()
 const budget=Math.min(pool.length,11+Math.floor(rng()*5))
 while(chosen.length<budget){
  const motifs=new Set(chosen.filter(row=>row.physical).map(row=>row.source))
  const mass=pool.map(({r,logit})=>{
   const n=seen.get(r.source)??0,v=verbs.get(r.verb)??0
   if(n>=6||v>=2||r.physical&&motifs.size>=2&&!motifs.has(r.source))return 0
   return Math.exp(logit+(n>0?2.2:0)-1.25*v)
  })
  const total=sum(mass)
  if(!total)break
  const pick=draw(mass,rng)
  if(training){
   for(let i=0;i<pool.length;i++)if(mass[i]){
    const residual=Number(i===pick)-mass[i]/total
    for(const [k,v] of pool[i].keys)add(grad,k,residual*v)
   }
  }
  const {r}=pool[pick]
  chosen.push(r)
  seen.set(r.source,(seen.get(r.source)??0)+1)
  verbs.set(r.verb,(verbs.get(r.verb)??0)+1)
  for(let j=pool.length-1;j>=0;j--){
   const p=pool[j].r
   if(p.subject===r.subject&&r.verb===p.verb&&p.object===r.object)pool.splice(j,1)
  }
 }
 const citations=[]
 for(const b of library){
  if(b.year>=book.year)continue
  const known=new Set(words(b.text))
  const match=chosen.find(r=>r.object==='the '+r.source&&known.has(r.source))
  if(match)citations.push({t:239,source:match.source,subject:b.author.split(' ')[0],
   verb:'wrote of',object:match.object,from:b.author})
 }
 if(citations.length){
  const ref=citations[Math.floor(rng()*citations.length)]
  ref.t=rng()<.5?0:239
  chosen.push(ref)
 }
 const order={opened:-2,needed:-1,closed:1,covered:2}
 const rows=chosen.sort((a,b)=>a.t-b.t||Number(Boolean(b.from))-Number(Boolean(a.from))||(order[a.verb]||0)-(order[b.verb]||0))
 return {text:render(data,rows,library,rng),grad,rows}
}

export function run(data,books,seed,policy=data.patronage,{training=false,omit=-1,cache=null}={}){
 const society=createSociety(books,seed)
 const works=[]
 for(const [i,b] of books.entries()){
  const library=society.shelf(i)
  const facts=cache?cache[i]:subjects(data,b,seed)
  const {text,grad,rows}=i===omit?{text:'',grad:{},rows:[]}:compose(data,b,seed,library,facts,policy,training)
  const {events,reward}=society.publish(i,text)
  works.push({author:b.author,year:b.year,text,read:library.map(p=>p.author),events,reward,
   citation:rows.find(r=>r.from)?.from??null,sources:rows.map(r=>[r.t,r.source]),...(training?{grad}:{})})
 }
 for(const w of works){
  w.descendants=works.filter(p=>p.year>w.year&&p.read.includes(w.author)).length
  w.credit=w.reward+.14*Math.min(w.descendants,4)
 }
 return works
}
