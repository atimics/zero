import {realize} from './say.mjs'
import {table,stream,choose} from './table.mjs'

const first=s=>s.split(' ')[0]
const months='January February March April May June July August September October November December'.split(' ')
const units='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(' ')
const tens='zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split(' ')
export function number(n){
 if(n<20)return units[n]
 if(n>=100)return String(n)
 return tens[Math.floor(n/10)]+(n%10?'-'+units[n%10]:'')
}
const amount=(n,noun)=>number(n)+' '+noun+(n===1?'':'s')
const np=(head,det='the',quality)=>[det,quality,head].filter(Boolean).join(' ')
const pp=(link,object,free=false)=>({link,object,free})
const token=(type,form,prior=0)=>({type,form,prior})

// Project physical states and changes into unordered semantic roles. A
// proposition has an episode, phase, salience and optional relation to time.
function observations(b,seed,listener,memory){
 const {focus:d,visit:v,run,repeats,visits,years,failures,reflex}=memory
 const room=table(b,d,seed)
 const {oats,surface,light,meal,mark,utensil,ware:pieces}=room
 const guest=listener===d.guest?'you':first(d.guest)
 const theirs=listener===d.guest?'your':guest+'’s'
 const tool=np(utensil)
 const place=np('place',theirs),mug=np('cup'),theMeal=np(meal)
 const groups=[]
 function scene(name,day){
  const items=[]
  groups.push({name,t:day.t,items})
  return (kind,agent,verbs,patient,adjunct,weight=1)=>{
   items.push({kind,agent,verbs:verbs.split('|'),patient,adjunct,weight})
  }
 }
 const plural=p=>p==='knife'?'knives':p+'s'
 const set=scene('setting',d)
 set('season',np('light','the',light),'fell|lay',null,pp('across',np('table','the',surface),true),.9)
 set('count','I','set|laid',np('place','a','second'),pp('opposite','mine this morning'),3)
 for(const p of pieces){
  const n=np(p,'the','other')
  if(p===room.carry&&p!==utensil)set('handling','I','carried|brought',np(plural(p),'both'),pp('together',''),.7)
  if(p===utensil)set('alignment','I','laid|placed',n,pp('along',np('edge','the','worn')),1.4)
  if(p===pieces[0])set('mark',n,'covered|hid',np(mark),pp('in',np('wood')),1.6)
 }
 if(room.division){
  set('division','I',oats?'divided':'cut|broke',theMeal,pp('in','two'),1.4)
  set('portion',np(room.portion,'the','first'),'went',null,pp('to',place),2)
 }
 if(room.catchLight)set('glint',np(utensil==='knife'?'blade':utensil),'caught',np('light'),null,1)
 if(v){
  const past=table(b,v,seed)
  const by=pp('by',np(v.place))
  const recall=scene('company',v)
  recall('memory','I','remember',np('morning','one'),pp('in',months[v.month-1]),3)
  recall('seat',guest,'sat',null,by,3)
  recall('sun',np('light','the',past.light),'reached|touched',np('hands',theirs),pp('across',np('table')),1.2)
  if(past.open)recall('wind',np('air','the','morning'),'came',null,pp('through',np('window','the','open')),1.1)
  if(past.division)recall('share','we','divided|shared',theMeal,pp('between','us'),1.5)
  recall('food',np(v.dish),v.dish==='oats'?'were':'was',v.thermal,null,.85)
  if(v.touch==='caught')recall('touch',np('chip'),'caught|scratched',np('lip','my'),null,1)
  else if(v.touch==='turned')recall('turn','I','turned',mug,pp('in',np('hands','my')),.85)
  if(v.feeling==='comfort')recall('safety','I','felt','safe',pp('there',''),1)

 }
 const learned=scene('habit',d)
 const stretch=run.length
 if(years>0)learned('routine','we','had shared',np('table','this'),pp('for',amount(years,'year')),1.6)
 const significant=b.history.filter(e=>e.year<=d.year&&[e.actor,e.target].includes(b.author)&&[e.actor,e.target].includes(d.guest)&&['blood','war','exile','mercy','peace','marriage','letter'].includes(e.kind)).at(-1)
 if(significant){
  const me=significant.actor===b.author
  const a=me?'I':guest,p=me?guest:'me'
  const action={war:'fought',exile:'fled',blood:'wounded',letter:'written',marriage:'married',mercy:'forgiven',peace:'made'}
  const kind=significant.kind
  learned('history',a,'had '+action[kind],kind==='peace'?'peace':['exile','letter'].includes(kind)?null:p,
    kind==='letter'?pp('to',p):kind==='peace'?pp('with',p):null,2.4)
 }
 if(stretch>0)learned('frequency','I','had set|had laid',place,pp('on',amount(stretch,'other morning'),true),2)
 if(d.habit>.35){
  learned('habit',np('hand','my'),'knew',np('distance'),pp('across',np('table')),1.8)
  if(d.stress>.25)learned('reach','I','drew back',np('hand','my'),null,1.2)
 }
 if(room.division&&d.stress<.25)learned('division',np('half','one'),'belonged',null,pp('to',guest),1.3)
 if(d.ache>.5)learned('listening','I','listened',null,pp('for',np('step',theirs)),1.8)
 if(repeats.length>5)learned('recognition','I','knew',np('weight'),pp('of',np(utensil,theirs)),1)
 if(d.stress>.25)learned('hands',np('hands','my'),'trembled',null,pp('over',np('table')),1.2)
 const wait=scene('waiting',d)
 const seat=guest==='you'?'your':theirs
 wait('return',np('chair',seat),'stood|remained','empty',null,3)
 wait('duration','I','waited',null,pp('for',d.delay===30?'half an hour':amount(d.delay,'minute'),true),2)
 wait('sound',np(room.noise),({latch:'clicked',hinge:'creaked',shutter:'tapped',floorboard:'creaked'})[room.noise],null,pp('in',room.noise==='shutter'?np('wind'):np('silence')),1.3)
 wait('startle','I','looked up|turned',null,pp('towards',np(room.noise==='shutter'?'window':'door')),1.3)
 wait('arrival','no one','came',null,null,2)
 wait('shadow',np('shadow','the',room.cold?'long':'narrow'),'moved|crept',null,pp('across',room.shift>3?place:np('wood')),1.2)
 if(room.saved&&room.shift>4)wait('untouched',np(room.portion,theirs),'lay','untouched',null,1.1)
 const eat=scene('meal',d)
 if(reflex.length&&failures.length&&d.touch==='turned')
  eat('learned',np('thumb','my'),'found',np('chip'),pp('before',np('lips','my')),2)
 eat('contact','I','raised|lifted',mug,pp('to',np('mouth','my')),1.4)
 if(d.touch==='caught'){
  eat('chip',np('chip'),'caught|scratched',np('lip','my'),null,2)
  eat('pain',np('lip','my'),'stung',null,null,1.1)
 }else if(d.touch==='turned'){
  eat('avoidance','I','turned',mug,pp('in',np('hands','my')),1.3)
  eat('edge',np('lip','my'),'found',np('side','the','smooth'),null,1.6)
 }else eat('smooth',np('rim'),'felt','smooth',pp('against',np('lip','my')),2)
 eat('cooling',np(d.dish),oats?'were':d.dish==='water'?'was':'had grown',d.thermal,pp('by','then',true),2)
 if(oats)eat('taste',np('honey'),'clung',null,pp('to',np('back')+' of '+tool),1.6)
 else if(d.dish==='milk'&&d.delay>12)eat('taste',np('skin','a','thin'),'formed',null,pp('on',np('milk')),1.6)
 else eat('taste',np(d.dish),'tasted',d.taste,null,.6)
 eat('texture',theMeal,oats?'had grown':'was',d.texture,null,1)
 eat('eating','I','ate|finished',np(oats?'share':'slice','my'),pp('alone',''),1.4)
 const clear=scene('clearing',d)
 for(const piece of room.cleared){
  if(!piece.seat&&piece.washed)clear('wash','I','washed|rinsed',np(piece.piece,'my'),null,piece.piece===utensil?1.6:.45)
 }
 if(room.dry){
  clear('unused',np(room.dry.piece,theirs),'was|remained','clean',null,2)
  clear('dry','I','put|laid',np(room.dry.piece,'the','clean'),pp('back in',np('drawer')),1.5)
 }
 if(room.saved)clear('save','I','kept|saved',np(room.portion,'the','other'),pp('for',guest),1.5)
 clear('lifting','I','lifted|moved',np(pieces[0],theirs),null,1.4)
 clear('trace',np(room.wet,'a','wet'),'marked',place,null,1.4)
 if(room.tidied)clear('wiping','I','wiped',np('table'),pp('with',np('sleeve','my')),1.1)
 clear('mark',np(mark),'showed|appeared',null,pp('again',''),2)
 // Move the shared recollection as a unit, separate from this morning.
 const recall=groups.find(x=>x.name==='company')
 if(recall&&v.recall.place>d.recall.touch){
  groups.splice(groups.indexOf(recall),1)
  groups.unshift(recall)
 }
 if(groups.find(x=>x.name==='habit').items.length<3){
  const i=groups.findIndex(x=>x.name==='habit')
  groups[i+1].items.unshift(...groups.splice(i,1)[0].items)
 }
 return groups
}

const head=a=>['I','you','we','it'].includes(a)?'p':'n'
const cap=s=>s.charAt(0).toUpperCase()+s.slice(1)
const length=s=>s.split(/\s+/).length
const bucket=s=>Math.min(5,Math.floor(length(s)/6))
function sample(row,rng,choices=Object.keys(row)){
 const w=choices.map(k=>row[k]||0)
 let n=rng()*w.reduce((a,b)=>a+b,0)
 return choices.find((k,i)=>(n-=w[i])<0)??choices[0]
}
export function paragraph(data,g,rng,used){
 const m=data.prose
 const byKind=new Map()
 for(const item of g.items){
  const rank=item.weight*(.7+.6*rng())
  if(rank>(byKind.get(item.kind)?.rank??0))byKind.set(item.kind,{rank,item})
 }
 const goal=Number(sample(m.sizes,rng,['4','5','6']))
 const keep=[...byKind.values()].sort((a,b)=>b.rank-a.rank).slice(0,goal+(g.name==='meal'||g.name==='setting'?1:2)).map(x=>x.item)
 const selected=g.items.filter(x=>keep.includes(x))
 const clauses=[]
 for(const f of selected){
  const {agent:a,patient:p,adjunct:q}=f
  const fact={actor:token(a==='I'?'i':'S',a),
    action:f.verbs.map(v=>token('V',v,used.has(v)?-1.5:0))}
  if(p)fact.patient=token('O',p)
  let text=realize(data,fact,rng).slice(0,-1)
  const v=f.verbs.find(v=>(' '+text+' ').includes(' '+v+' '))||f.verbs[0]
  used.add(v)
  if(a!=='I'&&text.startsWith(cap(a)))text=a+text.slice(a.length)
  const adjunct=q?[q.link,q.object].filter(Boolean).join(' '):''
  clauses.push({a,text,adjunct,free:q?.free,kind:f.kind})
 }
 // Search over sentence breaks, clause joins, and adjunct placement.
 let states=[{i:0,prev:'^',head:'^',lines:[],score:0,joins:[]}]
 const done=[]
 while(states.length){
  const next=[]
  for(const s of states){
   if(s.i===clauses.length){done.push(s);continue}
   const c=clauses[s.i],d=clauses[s.i+1]
   const tail=x=>[x.text,x.adjunct].filter(Boolean).join(' ')
   for(const front of c.free?[true,false]:[false]){
    const opening=front?c.adjunct+', '+c.text:tail(c)
    const h=front?'l':head(c.a)
    const target=Number(sample(m.length[s.prev],rng,['0','1','2','3']))
    const row=m.joins[h+(d?head(d.a):'p')]||{}
    const links=['']
    if(d&&!['trace','arrival','unused'].includes(d.kind)&&c.kind!=='memory'&&d.kind!=='mark'&&c.kind!=='arrival'&&c.kind!=='history')links.push('and')
    if(d&&['arrival','unused'].includes(d.kind))links.push('but')
    if(d&&c.kind==='sound'&&d.kind==='startle')links.push('so')
    for(const join of links){
     let line=cap(opening)
     if(join){
      const same=c.a===d.a&&d.text.startsWith(d.a+' ')
      const cont=same?tail(d).slice(d.a.length+1):tail(d)
      line+=(same?' ':', ')+join+' '+cont
     }
     const choice=(front ? .55:0)+Math.log(1+(m.starts[s.head][h]||0))*.22
     const rhythm=-Math.abs(bucket(line)-target)*.68
     const echo=s.lines.at(-1)?.split(' ')[0]===line.split(' ')[0]?1.5:0
     const assoc=join?Math.log(1+(row[join]||0))*.12-.63:0
     const repeat=join&&s.joins.includes(join)?1.2:0
     const score=s.score+rhythm+choice-1.45+assoc-echo-repeat+rng()*.55
     next.push({i:s.i+(join?2:1),prev:bucket(line),head:h,lines:[...s.lines,line+'.'],score,joins:[...s.joins,join]})
    }
   }
  }
  states=next.sort((a,b)=>b.score-a.score).slice(0,48)
 }
 const value=s=>s.score-1.3*Math.abs(s.lines.length-goal)
 const best=done.sort((a,b)=>value(b)-value(a))[0]
 return {section:g.name,t:g.t,text:best.lines.join(' '),facts:selected.map(x=>x.kind)}
}

export function writePage(data,b,days,seed,listener='visitor'){
 const memory=choose(days)
 if(!memory)return null
 const rng=stream([seed,b.author,'page'].join('|')),used=new Set()
 const paragraphs=observations(b,seed,listener,memory).map(g=>paragraph(data,g,rng,used))
 return {t:memory.focus.t,paragraphs,text:paragraphs.map(p=>p.text).join('\n\n')}
}
