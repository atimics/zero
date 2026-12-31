import {calendar,attend} from './routines.mjs'
import {table,stream} from './table.mjs'
import {paragraph,number} from './page.mjs'

const patina={
 linen:['cloth','soft'],wool:['wool','thin'],leather:['leather','supple'],
 wood:['wood','smooth'],oak:['oak','smooth'],bone:['bone','yellow'],
 clay:['glaze','dull'],steel:['steel','dull'],wax:['wick','black'],quill:['point','blunt']
}
const months='January February March April May June July August September October November December'.split(' ')
const np=(det,...parts)=>[det,...parts].filter(Boolean).join(' ')
const pp=(link,object,free=false)=>({link,object,free})
const the=(...args)=>np('the',...args)
const span=(n,unit)=>np(number(n),unit+(n===1?'':'s'))

// Build scenes only after scoring. Semantic roles go through the same word
// ordering and paragraph search as the historical page mode.
export function notice(data,book,days,seed,listener='visitor',at=null){
 const world=[...calendar(book,at===null?days:days.slice(0,at+1),seed)]
 const ranked=attend(data.attention,at===null?world.slice(12).flat():world[at])
 const winner=ranked[0]
 if(!winner)return null
 const {t,id,guest,last,depth,item,uses}=winner
 const here=days[t]
 const you=listener===guest
 const who=you?'you':guest.split(' ')[0],owner=you?'your':who+'’s'
 const [noun,verb,result,rest,where,material]=item
 const mine=np('my',noun),other=np(owner,noun)
 const rng=stream([book.author,seed,t,id,'notice'].join('|'))
 const used=new Set(),paragraphs=[]
 const trail=[]
 const focus=world.slice(last+1,t+1).map(rs=>rs[id]).filter(r=>r.broken&&r.guest===guest)
 function scene(section,time){
  const items=[]
  trail.push({section,t:time,items})
  return (agent,v,patient,adjunct)=>items.push({kind:String(items.length),agent,verbs:v.split('|'),patient,adjunct,weight:1})
 }
 function daylight(add,time){
  const d=days[time],room=table(book,d,seed)
  add(the(room.light,'light'),'fell|lay',null,pp('across',the(room.surface,'table'),true))
  if(room.open)add(the('window'),'stood','open')
  if(d.touch==='caught')add(the('chip'),'caught',np('my','lip'))
  if(d.touch==='turned')add('I','turned',the('cup'),pp('in',np('my','hands')))
 }
 const context=attend(data.attention,world[t]).filter(r=>r.id!==id&&r.depth!=='silence')
 if(depth==='page'){
  const then=days[last],back=scene('Together',last)
  back('I','remember',np('one','morning'),pp('in',months[then.month-1]))
  back(who,'sat',null,pp('by',the(then.place)))
  back(who,verb,you?other:the(noun))
  back('I',verb,'mine')
  if(then.feeling==='comfort')back('I','felt','safe',pp('there',''))
  const [surface,worn]=patina[material]
  if(world[last][id].wear[1]>24)back(the(surface),'had grown',worn,pp('with','use'))
  const shared=world.slice(0,last+1).map(rows=>rows[id]).filter(r=>r.shared&&r.guest===guest)
  if(uses>1&&last-shared[0].t>=12){
   const first=shared[0],history=scene('Habit',first.t)
   const elapsed=last-first.t
   history('I','remember',np('one',months[days[first.t].month-1]))
   history('we','sat',null,pp('together',''))
   history(mine,'was',null,pp('beside',other))
   daylight(history,first.t)
   if(elapsed>=12)history('we','shared',np('this','table'),pp('for',span(Math.floor(elapsed/12),'year'),true))
  }
  const events=book.history.filter(e=>e.year>then.year&&e.year<=here.year&&[e.actor,e.target].includes(guest)&&[e.actor,e.target].includes(book.author))
  const changes={trust:'trusted',love:'loved',war:'fought',blood:'wounded',mercy:'forgiven',marriage:'married',letter:'written to'}
  const event=events.filter(e=>changes[e.kind]).at(-1)
  if(focus.length>1){
   const start=focus[0],gap=scene('Interruption',start.t)
   gap('I',verb,mine,pp('in',months[days[start.t].month-1],true))
   gap(other,'was|remained',rest)
   if(!days[start.t].present)gap('I','ate',null,pp('alone',''))
   gap('I','waited',null,pp('for',span(days[start.t].delay,'minute')))
  }
  const now=scene('This morning',t)
  if(event){
   const me=event.actor===book.author
   now(me?'I':who,'had '+changes[event.kind],me?who:'me')
   trail.at(-1).items.at(-1).kind='history'
  }
  now('I','remember',the('light'),pp('in',months[here.month-1]))
  daylight(now,t)
  if(here.present)now(who,'sat',null,pp('by',the(here.place)))
  else now('I','waited',null,pp('for',span(here.delay,'minute'),true))
  const meal=scene('Breakfast',t)
  const room=table(book,here,seed)
  if(noun!=='cup'&&here.touch==='smooth')meal('I','lifted|raised',the('cup'),pp('to',np('my','mouth')))
  if(!room.oats)meal(the(here.dish),'was',here.thermal)
  meal(the(room.meal),room.oats?'were':'was',room.oats?here.thermal+' and '+here.texture:here.texture)
  if(!here.present&&focus.length===1)meal('I','ate',null,pp('alone',''))
  const contrast=context.length?scene('Alongside',t):null
  for(const r of context.slice(0,2)){
   const [n,v,a,b]=r.item
   contrast('I',v,np('my',n))
   contrast(np(owner,n),'remained|was',b)
  }
 }
 if(depth!=='silence'){
  const end=scene('What returns',t)
  if(depth==='page'){
   end('I',verb,mine)
   const [surface,worn]=patina[material]
   if(winner.wear[0]>24&&world[last][id].wear[1]<=24)end(the(surface),'had grown',worn,pp('with','use'))
   if(!result.startsWith(verb.split(' ')[0]))end(mine,'was',result)
  }
  end(other,'remained|was',rest)
  if(depth==='page'&&focus.length>2)end('I','knew',np('its','place'),pp('on',the(where)))
 }
 trail.sort((a,b)=>a.t-b.t)
 for(const s of trail)paragraphs.push(paragraph(data,s,rng,used))
 const trace=ranked.filter(r=>r.t===t).map(r=>({object:r.item[0],once:r.once,often:r.often,depth:r.depth}))
 return {t,last,depth,object:noun,count:world.length*world[0].length,trace,paragraphs,text:paragraphs.map(p=>p.text).join('\n\n')}
}
