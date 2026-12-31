import {simulate} from './world.mjs'
import {rank} from './impact.mjs'
import {mornings} from './interior.mjs'

const first=name=>name.split(' ')[0]
const the=n=>'the '+n
const relations={
 love:'loved',marriage:'married',letter:'wrote to',faith:'prayed for',peace:'made peace with',
 war:'fought',mercy:'forgave',trust:'trusted',doubt:'doubted',blood:'wounded'
}
const holdings={secure:'the family land',poor:'little',contested:'disputed land'}
const acts={share:'shared',hide:'hid',sell:'sold',give:'gave away',avoid:'avoided',
 recover:'retrieved',lose:'lost',save:'saved',mend:'mended'}
const use={blanket:'folded',scarf:'wore',pillow:'turned',towel:'unfolded',apron:'tied',
 basket:'carried',shawl:'wore',quilt:'spread',brush:'used',ribbon:'tied',purse:'opened',book:'read'}
const part={blanket:'binding',scarf:'fringe',pillow:'seam',towel:'hem',apron:'hem',
 basket:'rim',shawl:'fringe',quilt:'seam',brush:'handle',ribbon:'edge',purse:'clasp',book:'binding'}

// Unordered candidate meanings. No ordering, word joins or punctuation here.
// Retain a few distinct high-impact objects plus rare irreversible departures.
export function subjects(data,book,seed){
 const world=simulate(book,seed),days=mornings(book,seed)
 const seen=new Set(),pool=[]
 function offer(t,source,subject,verb,object,weight){
  const id=[subject,verb,object].join('|')
  if(seen.has(id)||t<0||t>=world.length)return
  seen.add(id)
  pool.push({t,subject,verb,object,physical:Object.hasOwn(part,source),weight:Math.min(1,weight),source})
 }
 for(const {year,kind,actor,target} of book.history){
  const t=(year-book.year+19)*12
  const subject=actor===book.author?'I':first(actor)
  if(holdings[kind])offer(t,kind,subject,'inherited',holdings[kind],.72)
  if(kind==='exile')offer(t,kind,subject,'left','home',.87)
  if(relations[kind])offer(t,kind,subject,relations[kind],target===book.author?'me':first(target),.9)
 }
 const ranked=rank(data.impact,world)
 const objects=[...new Set(ranked.map(r=>r.object))].slice(0,3)
 const count=new Set(),frequency=new Map()
 const candidates=[]
 for(const row of ranked){
  const {action,object,score}=row
  if(action==='keep')continue
  const irrevocable=['sell','lose','give'].includes(action)
  if(!objects.includes(object)&&!irrevocable)continue
  const key=object+'|'+action
  if(count.has(key))continue
  count.add(key)
  const base=irrevocable ? .80 : action==='use' ? .34 : .52
  candidates.push({row,weight:base+.45*score})
 }
 for(const {row,weight} of candidates.sort((a,b)=>b.weight-a.weight)){
  const {object,action,t,person,attachment,condition,pain,present}=row
  const n=frequency.get(action)||0
  if(n>=3)continue
  frequency.set(action,n+1)
  const noun=the(object)
  const verb=action==='use'?use[object]:acts[action]
  offer(t,object,row.shared?'we':'I',verb,noun,weight)
  if(action==='mend'){
   const prior=world[t-1]?.find(r=>r.object===object)
   if(prior?.wear>.55)offer(t-1,object,the(part[object]),'needed','mending',weight*.84)
  }
  if(['use','share','mend'].includes(action)){
   const surface={linen:'cool',silk:'smooth',wool:'rough',leather:'smooth',cotton:'soft',willow:'rough',wood:'warm',paper:'dry'}
   offer(t,object,the(row.material),'felt',surface[row.material],weight*.8)
   if(action==='share'&&person)offer(t,object,first(person),'touched',noun,weight*.89)
  }
  if(condition!=='sound'&&action!=='mend')
   offer(t,object,noun,'was',condition,weight*.76)
  if(action==='sell')offer(t,object,'I','needed','money',.78)
  if(action==='hide'){
   offer(t,object,'I','closed',the('chest'),weight*.83)
   offer(t,object,noun,'lay in',the('chest'),weight*.73)
  }
  if(action==='recover')offer(t,object,'I','opened',the('chest'),weight*.83)
  if(person&&!present&&pain>.35)offer(t,object,'I','missed',first(person),.82)
  if(person&&row.shared&&attachment>.65)
   offer(t,object,'I','remembered',first(person)+'’s hands',.72)
 }
 // Tactile and social traces come from the strongest remembered interruptions.
 for(const day of days.slice().sort((a,b)=>b.ache+b.stress-a.ache-a.stress)){
  const {t,dish,thermal,touch,guest,feeling}=day
  if(day.lapse){
   offer(t,'table','I','set','a second place',.82)
   offer(t,'table',first(guest)+'’s chair','was','empty',.74)
   offer(t,'table',the(dish),dish==='oats'?'were':'was',thermal,.52)
  }
  if(touch==='caught')offer(t,'cup',the('chip'),'caught','my lip',.55)
  if(touch==='turned')offer(t,'cup','I','turned',the('cup'),.54)
  if(feeling==='comfort')offer(t,'table','I','felt','safe',.64)
 }
 // Fill the pool even for short histories with no shared household.
 if(pool.length<25)for(const r of ranked){
  if(r.action==='use')offer(r.t,r.object,'I',use[r.object],the(r.object),.4)
  if(r.condition!=='sound')offer(r.t,r.object,the(r.object),'was',r.condition,.36)
  if(pool.length>=25)break
 }
 return pool.sort((a,b)=>b.weight-a.weight).slice(0,55)
}
