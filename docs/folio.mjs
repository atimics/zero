import {paragraph,number} from './page.mjs'
import {stream,table} from './table.mjs'
import {mornings} from './interior.mjs'

// Object affordances and parts. No complete lines in the lexicon.
const handle={blanket:'folded',scarf:'wore',pillow:'turned',towel:'unfolded',apron:'tied',basket:'carried',shawl:'wore',quilt:'spread',brush:'used',ribbon:'tied',purse:'opened',book:'read'}
const parts={blanket:'binding',scarf:'fringe',pillow:'seam',towel:'hem',apron:'hem',basket:'rim',shawl:'fringe',quilt:'seam',brush:'handle',ribbon:'edge',purse:'clasp',book:'binding'}
const repair={willow:'bound',wood:'bound',paper:'mended',leather:'stitched'}
const touch={linen:'cool',wool:'rough',paper:'dry',leather:'smooth',wood:'warm',willow:'rough',cotton:'soft',silk:'cool'}
const changes={trust:'trusted',love:'loved',war:'fought',blood:'wounded',mercy:'forgiven',marriage:'married',letter:'written to',doubt:'doubted'}
const verbs={hide:'hid',recover:'took',sell:'sold',give:'gave',lose:'lost',save:'saved',keep:'kept',avoid:'left'}
const months='January February March April May June July August September October November December'.split(' ')
const pp=(link,object,free=false)=>({link,object,free})
const np=(...parts)=>parts.filter(Boolean).join(' ')
const the=(...parts)=>np('the',...parts)
const span=(n,unit)=>np(number(n),unit+(n===1?'':'s'))
const terminal=new Set(['sell','lose','give'])

// Retrospective reading. Start with the most consequential decision, then
// recover provenance, consequences, and a small set of distinct actions.
function episodes(ranked){
 const focus=ranked[0]
 const line=ranked.filter(r=>r.object===focus.object)
 const timeline=line.slice().sort((a,b)=>a.t-b.t)
 const selected=[focus]
 function add(r){
  if(!r||selected.some(x=>x.action===r.action||x.t===r.t))return
  selected.push(r)
 }
 add(line.find(r=>r.shared&&r.t<=focus.t)||timeline.find(r=>r.shared))
 const last=timeline.at(-1)
 if(terminal.has(last.action))add(last)
 const opposite={hide:'recover',recover:'hide',avoid:'use',use:'avoid',keep:'share',share:'avoid'}
 const contrast=opposite[focus.action]
 add(line.find(r=>r.action===contrast))
 for(const row of line){
  if(selected.length>=5)break
  if(row.action==='keep')continue
  if(selected.every(x=>Math.abs(x.t-row.t)>1))add(row)
 }
 // Restore transitions across skipped months, especially the opening
 // of a chest before the object can be handled again.
 const ordered=selected.sort((a,b)=>a.t-b.t)
 return ordered.flatMap((row,i)=>{
  const before=ordered[i-1]
  if(before?.place==='chest'&&before.action!=='recover'&&row.place!=='chest'){
   const opening=timeline.find(x=>x.t>before.t&&x.t<row.t&&x.action==='recover')
   if(opening)return [opening,row]
  }
  return [row]
 })
}

export function writeFolio(data,book,world,ranked,seed,listener='visitor'){
 if(!ranked.length)return null
 const {object,t}=ranked[0],days=mornings(book,seed)
 const rng=stream([book.author,seed,object,'folio'].join('|')),used=new Set()
 const scenes=episodes(ranked)
 // Let the highest ranked permanent departure elsewhere in the house
 // interrupt the story, only while the focal possession was still there.
 const loss=ranked.find(r=>r.object!==object&&terminal.has(r.action)&&
  r.t<scenes.at(-1).t&&!scenes.some(s=>s.t===r.t))
 if(loss)scenes.push(loss)
 scenes.sort((a,b)=>a.t-b.t)
 const part=the(parts[object]||'edge'),name=the(object)
 const paragraphs=[]
 let prev=null,historyAt=-1,seenTouch=false
 for(const r of scenes){
  const {action,material,person}=r
  const day=days[r.t],room=table(book,day,seed)
  const who=person===listener?'you':person?.split(' ')[0]
  const items=[]
  function say(agent,v,patient,adjunct,kind=String(items.length)){
   items.push({kind,agent,verbs:v.split('|'),patient,adjunct,weight:1})
  }
  const elapsed=prev?r.t-prev.t:0
  const time=elapsed>=24?pp(span(Math.floor(elapsed/12),'year'),'later',true)
    :elapsed===1?pp('the','next month',true):pp('in',months[day.month-1],true)
  const event=book.history.filter(e=>e.year<=day.year&&e.year>historyAt&&changes[e.kind]&&
   [e.actor,e.target].includes(book.author)&&[e.actor,e.target].includes(person)).at(-1)
  if(event){
   const me=event.actor===book.author
   say(me?'I':who,'had '+changes[event.kind],me?who:'me',null,'history')
   historyAt=event.year
  }
  if(!prev&&r!==loss){
   say('I','remember',the(object),pp('in',months[day.month-1]),'memory')
   if(!event||action!=='share')say(the(room.light,'light'),'fell|lay',null,pp('across',the(room.surface,'table')))
  }
  const when=prev?time:null
  const ref=prev?name:'it'
  const inRoom=pp('in',the(r.place))
  const where=action==='recover'?pp('from',the('chest')):inRoom
  if(r===loss){
   const witness=world[r.t].find(x=>x.object===object)
   if(action==='sell')say('I','needed','money')
   say('I',verbs[action],the(r.object),action==='give'?pp('to',who):time)
   if(witness){
    say(name,'was',null,pp('in',the(witness.place)))
    if(witness.condition!=='sound')say(the(witness.material),'was',witness.condition)
   }
  }else if(action==='share'){
   if(who&&day.place)say(who,'sat',null,pp('by',the(day.place)))
   say('we','shared',name,when&&elapsed<24?when:null)
   if(r.attachment>.6)say('I','knew',np(who==='you'?'your':who+'’s','hands'),pp('by','touch'))
   else if(day.feeling==='comfort')say('I','felt','safe',pp('there',''))
  }else if(action==='give'){
   say('I','gave',name,pp('to',who))
  }else if(action==='avoid'){
   say('I','left',name,pp('untouched',''))
   if(day.lapse)say('I','set',np('a','second','place'))
   if(day.touch==='caught')say(the('chip'),'caught',np('my','lip'))
   if(!r.present&&person){
    say(the(day.dish),day.dish==='oats'?'were':'was',day.thermal)
    say('I','ate',null,pp('alone',''))
   }
  }else if(action==='mend'){
   say(name,'needed','mending',when)
   say('I',repair[material]||'sewed',part,inRoom)
  }else if(action==='use'){
   say('I',handle[object]||'used',name,when)
  }else{
   if(r.scarcity>.65&&action==='sell')say('I','needed','money')
   const local=['hide','recover','keep'].includes(action)
   say('I',verbs[action],local?name:ref,local?where:when)
  }
  if(!seenTouch&&['use','share','mend','recover','hide'].includes(action)&&touch[material]){
   say(the(material),'felt',touch[material],pp('against',np('my','palm')))
   seenTouch=true
  }else if(!terminal.has(action)&&r.condition!=='sound'&&r.condition!==prev?.condition){
   say(the(material),'was',r.condition)
  }
  if(action==='hide')say('I','closed|lowered',the('lid'))
  if(action==='recover'){
   let n=0
   for(let j=r.t-1;j>=0&&world[j].some(e=>e.object===object&&e.place==='chest');j--)n++
   if(n>0)say(name,'had lain',null,pp('there for',n>=24?span(Math.floor(n/12),'year'):span(n,'month')))
  }
  if(r===scenes.at(-1)&&terminal.has(action)&&prev)say('I','remember',part)
  const out=paragraph(data,{name:'folio',t:r.t,items},rng,used)
  paragraphs.push({t:r.t,text:out.text,object:r.object,action})
  prev=r
 }
 return {object,t,text:paragraphs.map(p=>p.text).join('\n\n'),paragraphs}
}
