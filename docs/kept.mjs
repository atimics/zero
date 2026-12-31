import {simulate} from './world.mjs'
import {rank} from './impact.mjs'
import {writeFolio} from './folio.mjs'

export function readLife(data,book,seed,listener='visitor'){
 const world=simulate(book,seed),ranked=rank(data.impact,world)
 const folio=writeFolio(data,book,world,ranked,seed,listener)
 const alternate=simulate(book,seed,{memory:false})
 return {folio,world,alternate,estimate:ranked[0].score}
}
export function trace(life,object){
 const get=rows=>rows.find(r=>r.object===object)?.action??'gone'
 return life.world.map((rows,t)=>{
  const actual=get(rows),control=get(life.alternate[t])
  return {t,actual,control,changed:actual!==control}
 })
}
const months='Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' ')
const label=(b,t)=>months[t%12]+' '+(b.year-19+Math.floor(t/12))
const el=(tag,txt='',cls='')=>{
 const x=document.createElement(tag)
 x.textContent=txt
 x.className=cls
 return x
}
function inspector(life,book){
 const {folio,estimate}=life
 const pane=el('details'),summary=el('summary','Trace the choices')
 const menu=el('select'),panel=el('div')
 menu.setAttribute('aria-label','Follow an object')
 for(const r of life.world[0])menu.add(new Option(r.object,r.object,false,r.object===folio.object))
 pane.append(summary,menu,panel)
 function render(){
  const rows=trace(life,menu.value),focus=menu.value===folio.object
  const strip=el('div','','months'),range=el('input'),key=el('div','','reading-key')
  range.type='range'
  range.min=0
  range.max=rows.length-1
  range.setAttribute('aria-label','Compare monthly choices')
  const update=t=>{
   range.value=t
   const r=rows[t],date=label(book,t)
   key.replaceChildren(el('small',date),el('div','With object memory · '+r.actual),el('div','Without it · '+r.control))
   range.setAttribute('aria-valuetext',date+' · '+r.actual+' versus '+r.control)
   strip.querySelector('.current')?.classList.remove('current')
   strip.children[t].classList.add('current')
  }
  for(const r of rows){
   const mark=el('i','',r.changed?'missed':r.actual==='gone'?'':'together')
   mark.title=label(book,r.t)+' · '+r.actual+' / '+r.control
   mark.onclick=()=>update(r.t)
   strip.append(mark)
  }
  range.oninput=()=>update(+range.value)
  const n=rows.filter(x=>x.changed).length
  const dates=el('div','','ticks')
  dates.append(el('span','Year '+(book.year-19)),el('span','Year '+book.year))
  panel.replaceChildren(el('div',n+' of 240 months differ in rust. Each column is one year.'),strip,dates,range,key)
  if(focus){
   const future=rows.slice(folio.t+1,folio.t+13)
   panel.append(el('div','At '+label(book,folio.t)+' the model expected '+(estimate*12).toFixed(1)+' different months in the next year. '+(future.length===12?'Observed '+future.filter(r=>r.changed).length+'.':'That year extends beyond the archive.')))
  }
  panel.append(el('div','Both lives start with the same history. The second run disables attachment, pain, avoidance and habit for all objects from the beginning.'))
  update(focus?folio.t:rows.find(r=>r.changed)?.t??0)
 }
 menu.onchange=render
 render()
 return pane
}
export function openSpread(log,data,state,listener){
 const pages=[],headers=[]
 const spread=el('div','','spread')
 for(const [branch,books] of data.lives.entries()){
  const book=books[state.index]
  const life=readLife(data,book,state.seed,listener)
  const page=el('div','','folio')
  const heading=el('small',branch?'II · Early discovery':'I · Original history')
  page.append(heading,el('h3','The '+life.folio.object))
  headers.push(heading)
  pages.push(page)
  for(const p of life.folio.paragraphs){
   const line=el('p',p.text)
   line.title=label(book,p.t)+' · '+p.action
   page.append(line)
  }
  page.append(inspector(life,book))
  spread.append(page)
 }
 const disputes=data.lives.map(books=>books[state.index].history.some(e=>e.kind==='contested'))
 if(disputes[0]!==disputes[1]){
  const bar=el('div','','blind'),prompt=el('span','Could you tell which inheritance was disputed?')
  const button=el('button','Read blind')
  button.type='button'
  const labels=headers.map(n=>n.textContent)
  const guess=pages.map((p,i)=>{
   const pick=el('button','This inheritance was disputed')
   pick.type='button'
   pick.onclick=()=>{
    prompt.textContent=disputes[i]?'Correct. The disputed inheritance was in '+labels[i].slice(labels[i].indexOf('·')+2)+'.':'The other household faced the dispute.'
    pages.forEach((v,k)=>{
     headers[k].textContent=labels[k]
     guess[k].remove()
     v.querySelector('details').hidden=false
    })
    bar.append(button)
   }
   return pick
  })
  button.onclick=()=>{
   const flip=Math.random()<.5
   button.remove()
   prompt.textContent='Which household faced the dispute? Choose below.'
   pages.forEach((v,i)=>{
    headers[i].textContent='Reading '+((flip?1-i:i)===0?'A':'B')
    v.querySelector('details').hidden=true
    v.append(guess[i])
   })
   spread.replaceChildren(...(flip?pages.slice().reverse():pages))
  }
  bar.append(prompt,button)
  log.append(bar)
 }
 log.append(spread)
}
