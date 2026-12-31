import {run} from './authorship.mjs'

const el=(tag,text='',cls='')=>{
 const x=document.createElement(tag)
 x.textContent=text
 x.className=cls
 return x
}
const actions={lend:'lent it',read:'read it',copy:'made a copy',reconcile:'reconciled',conceal:'sealed it',ostracize:'broke contact'}
const name=s=>s.split(' ')[0]
let saved
function edition(data,seed){
 if(saved?.seed!==seed)saved={seed,works:data.lives.map(books=>run(data,books,seed))}
 return saved.works
}
export function circulationView(target,data,state,choose){
 const {seed,index}=state
 const editions=edition(data,seed)
 const intro=el('div','','press-intro')
 intro.append(el('span','Four generations of writing. Follow a name to its manuscript.'))
 const spread=el('div','','spread press')
 target.append(intro,spread)
 for(const [branch,works] of editions.entries()){
  const item=works[index],column=el('div','','folio')
  function link(author){
   const b=el('button',name(author),'reference')
   b.title=author
   b.onclick=()=>choose(works.findIndex(w=>w.author===author))
   return b
  }
  column.append(el('small',branch?'II · Early discovery':'I · Original history'))
  for(const p of item.text.split('\n\n'))column.append(el('p',p||'[Silence]'))
  const history=el('div','','marginal')
  history.append(el('small','Readers'))
  if(!item.events.length)history.append(el('div','No readers reached'))
  for(const e of item.events){
   const row=el('div')
   row.append(link(e.reader),' '+actions[e.action]+(e.copied&&e.action!=='copy'?' · copied':'')+
    (e.lent&&e.action!=='lend'?' · lent':''))
   row.title='Trust '+e.before.toFixed(2)+' → '+e.after.toFixed(2)
   history.append(row)
  }
  if(item.citation){
   const note=el('div','Cites ')
   note.append(link(item.citation))
   history.append(note)
  }
  const trail=el('details')
  trail.append(el('summary','Trace this manuscript'))
  const reach=works.filter(w=>w.year>item.year&&w.read.includes(item.author))
  for(const [title,list] of [['Read before writing',item.read],['Reached later generations',reach.map(r=>r.author)]]){
   trail.append(el('small',title))
   const names=el('div','','catalogue')
   if(!list.length)names.textContent='None'
   for(const author of list)names.append(link(author))
   trail.append(names)
  }
  if(index<works.length-1){
   const remove=el('button','Withhold this manuscript','withhold')
   remove.onclick=()=>{
    const alternative=run(data,data.lives[branch],seed,data.patronage,{omit:index})
    const changed=works.filter((w,i)=>i>index&&w.text!==alternative[i].text)
    const result=el('div',changed.length+' of '+(works.length-1-index)+' later manuscripts changed.','comparison')
    for(const w of changed)result.append(' ',link(w.author))
    remove.replaceWith(result)
   }
   trail.append(remove)
  }
  column.append(history,trail)
  spread.append(column)
 }
}
