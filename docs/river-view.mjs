import {publishWorld} from './river.mjs'
const el=(tag,text='',cls='')=>{
 const n=document.createElement(tag)
 n.textContent=text
 n.className=cls
 return n
}
const labels={crown:'Crown',ember:'Ember cult',tide:'Tide cult',goblin:'Goblin council'}
const actions={ban:'Banned',smuggle:'Smuggled',copy:'Copied',reject:'Rejected',read:'Read'}
const sign=n=>(n>0?'+':'')+n.toFixed(3)
let last
export function riverView(log,data,state,choose){
 const {seed,index}=state
 if(last?.seed!==seed)last={seed,editions:data.lives.map(books=>publishWorld(data,books,seed,data.testimony.record))}
 const spread=el('div','','spread press river')
 log.append(el('div','A dragon above the river. Two cults at the bell. Four accounts of who paid the tribute.','press-intro'),spread)
 for(const [branch,works] of last.editions.entries()){
  const w=works[index]
  const leaf=el('div','','folio')
  leaf.append(el('small',branch?'II · Early discovery':'I · Original history'))
  const status=el('div',w.forbidden?'Forbidden':'In circulation',w.forbidden?'writ banned':'writ')
  leaf.append(status)
  for(const p of w.text.split('\n\n'))leaf.append(el('p',p||'[Silence]'))
  const response=el('div','','marginal')
  response.append(el('small','Patron · '+labels[w.patron]))
  for(const e of w.events){
   const row=el('div','','reaction')
   row.append(el('span',labels[e.faction]),el('span',actions[e.action]),el('span',sign(e.delta)))
   response.append(row)
  }
  const details=el('details')
  details.append(el('summary','Audit the testimony'))
  details.append(el('div','Reader approval '+sign(w.popularity)+'. Select a claim to see how approval would change if it vanished.'))
  const picker=el('select')
  picker.setAttribute('aria-label','Choose a claim')
  const stats=el('div','','audit')
  for(const [j,c] of w.evidence.entries())picker.add(new Option((j+1)+' · '+c.words,j))
  const update=()=>{
   const c=w.evidence[picker.selectedIndex]
   if(!c)return
   const year=w.year-19+Math.floor(c.t/12)
   stats.replaceChildren(el('small','Year '+year+' · Month '+(c.t%12)),
    el('div',c.words),el('div',c.witness?'Witnessed':c.truth?'True report':'False report'),
    el('div','Approval without this claim '+sign(w.popularity+c.cost)),
    el('div',c.banLifted?'Removal lifts the ban.':c.costly?'Costly testimony.':''))
  }
  picker.onchange=update
  update()
  details.append(picker,stats)
  const archive=el('details')
  archive.append(el('summary','Trace the copies'))
  for(const [title,list] of [['Available before writing',w.read],['Reached through copies',works.flatMap((p,id)=>{
   const route=p.read.find(b=>b.id===index)
   return route?[{...route,id,author:p.author}]:[]
  })]]){
   archive.append(el('small',title))
   if(!list.length)archive.append(el('div','None recorded'))
   for(const p of list){
    const link=el('button',p.author,'reference')
    link.onclick=()=>choose(p.id)
    const route=el('div')
    route.append(link,' · '+labels[p.via]+(p.forbidden?' · clandestine':''))
    archive.append(route)
   }
  }
  leaf.append(response,details,archive)
  spread.append(leaf)
 }
}
