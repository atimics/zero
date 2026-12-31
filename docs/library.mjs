import {tonguesView} from './tongues-view.mjs'
import {hatchView} from './hatch-view.mjs'
import {riverView} from './river-view.mjs'
import {circulationView} from './press.mjs'
import {openSpread} from './kept.mjs'
import {notice} from './notice.mjs'
import {writePage} from './page.mjs'
import {audiences} from './say.mjs'
import {household,reply,names,labels} from './memory.mjs'
const $=id=>document.getElementById(id), key='zero.library.v1'
const draw={
 cup:'M4 11H24V17Q24 26 14 26T4 17Z M24 13Q34 11 29 19L24 21M3 28H27M10 8Q7 6 11 3M17 8Q20 5 16 2',
 letter:'M3 7H29V25H3ZM3 7L16 18L29 7M3 25L12 15M29 25L20 15M13 17a3 3 0 1 0 6 0a3 3 0 1 0-6 0',
 cloak:'M10 8Q16-4 22 8L29 27Q21 31 16 26Q12 31 3 27ZM10 8Q16 14 22 8M16 12L12 27M16 12L20 27',
 key:'M17 10a7 7 0 1 0-14 0a7 7 0 1 0 14 0M15 15L29 29M21 21L25 17M25 25L29 21M12 9a2 2 0 1 1-4 0a2 2 0 0 1 4 0',
 comb:'M3 9Q16 3 29 9V14H3ZM4 14V24M7 14V25M10 14V24M13 14V25M16 14V24M19 14V25M22 14V24M25 14V25M28 14V24',
 needle:'M3 29L23 5Q32-1 27 8ZM24 7Q11 5 9 11T17 20T28 28',
 spoon:'M20 14C11 9 25-2 29 4S25 19 20 14L5 30Q0 31 3 27Z'
}
const node=(tag,text,cls)=>{let el=document.createElement(tag);el.textContent=text??'';if(cls)el.className=cls;return el}
function button(label,fn,on=false){
 const el=node('button',label,on?'on':'')
 el.type='button';el.onclick=fn;el.setAttribute('aria-pressed',String(on));return el
}
let state={branch:0,index:15,seed:1,threads:{}},data,mode='chat',objects,selected,book
const store=()=>{try{localStorage.setItem(key,JSON.stringify(state))}catch{$('status').textContent='Storage unavailable. Chats are temporary.'}}
const audience=()=>['chat','page','notice','kept'].includes(mode)?state.listener:'visitor'
const thread=()=>{
 const id=[state.branch,state.index,state.seed,mode]
 if(audience()!=='visitor')id.push(audience())
 return state.threads[id.join(':')]??=[]
}
const get=async name=>{const res=await fetch('./'+name+'.json');if(!res.ok)throw Error(name);return res.json()}
const ask=(prompt)=>{
 if(!prompt.trim())return
 const h=thread(),result=reply(data,book,objects,prompt.trim(),h,mode,audience())
 h.push({prompt:prompt.trim(),...result})
 if(h.length>40)h.shift()
 selected=result.id
 $('prompt').value=''
 store();conversation();inventory()
}
function choose(index){
 state.index=index;book=data.lives[state.branch][index]
 if(!audiences(book).includes(state.listener))state.listener='visitor'
 objects=household(data,state.branch,index,state.seed)
 selected=thread().at(-1)?.id||objects[0].id
 store();redraw()
}
function conversation(){
 const log=$('messages'),name=book.author.split(' ')[0]
 const tongues=mode==='tongues',hatch=mode==='hatch',river=mode==='river',society=mode==='society',paired=mode==='kept'||society||river||hatch||tongues,writing=mode==='compose',noticing=mode==='notice',paging=mode==='page'||noticing||paired,reading=mode==='books'
 $('name').textContent=tongues?'The travelling library':book.author
 $('role').textContent=(tongues?'Tongues of the river':hatch?'The first hatchling':river?'The river archive':society?'The circulating library':paired?'What we kept':noticing?'What returns':paging?'The second place':reading?'Manuscript':writing?'Compose with':'Conversation')+' · Year '+book.year
 $('clear').hidden=reading||paging
 document.querySelector('form').hidden=reading||paging
 $('prompt').placeholder=writing?'Give '+name+' an object or a subject…':'Ask '+name+' about a memory…'
 const show=(by,text)=>{
   const el=node('article')
   el.append(node('small',by,'author'),document.createTextNode(text))
   log.append(el)
   return el
 }
 log.replaceChildren()
 log.classList.toggle('leaf',paging)
 document.querySelector('main').classList.toggle('paired',paired)
 document.querySelector('main').classList.toggle('translating',tongues)
 if(paired){
  if(tongues)tonguesView(log,data,state)
  else if(hatch)hatchView(log,data,state)
  else if(river)riverView(log,data,state,choose)
  else if(society)circulationView(log,data,state,choose)
  else openSpread(log,data,state,audience())
  log.scrollTop=0
  return
 }
 if(paging){
  const days=objects.find(o=>o.id==='cup').days
  if(noticing){
   const picker=node('select'),out=node('div')
   picker.setAttribute('aria-label','Choose a morning')
   picker.add(new Option('Across twenty years','all'))
   for(const day of days)picker.add(new Option('Year '+day.year+' · Month '+day.month,day.t))
   function read(){
    const at=picker.value==='all'?null:Number(picker.value)
    const result=notice(data,book,days,state.seed,audience(),at)
    out.replaceChildren()
    if(!result||!result.text)out.append(node('small','[Silence]'))
    if(!result)return
    for(const p of result.paragraphs)out.append(node('p',p.text))
    const note=node('details'),d=days[result.t]
    note.append(node('summary','What drew attention · Year '+d.year+' · Month '+d.month))
    note.append(node('div','Estimated chance of the same interruption on at least three of the next six mornings.'))
    for(const r of result.trace)note.append(node('div',r.object+' · '+Math.round(100*r.often)+'% · '+r.depth))
    const last=days[result.last]
    note.append(node('div','Last shared use · Year '+last.year+' · Month '+last.month))
    note.append(diary(days,result.t))
    out.append(note)
   }
   picker.onchange=read
   log.append(picker,out)
   read()
   log.scrollTop=0
   return
  }
  const page=writePage(data,book,days,state.seed,audience())
  if(!page)log.append(node('small','No remembered breakfast with an empty second place.'))
  else {
   for(const p of page.paragraphs)log.append(node('p',p.text))
   for(const t of new Set([page.t,...page.paragraphs.map(p=>p.t)])){
    const note=node('details'),d=days[t]
    note.append(node('summary',(t===page.t?'The empty place':'The shared meal')+' · Year '+d.year+' · Month '+d.month))
    note.ontoggle=()=>{if(note.open&&!note.querySelector('.diary'))note.append(diary(days,t))}
    log.append(note)
   }
  }
  log.scrollTop=0
  return
 }
 if(reading){
  show('For '+(book.role==='future'?'an unborn child':book.recipient),book.final.join('\n'))
  log.append(node('small','ZERO 102 · Unedited first manuscript'))
  return
 }
 const h=thread()
 if(!h.length){
   if(writing)show('A new manuscript','Choose a keepsake or name a subject.')
   else show(name,reply(data,book,objects,'hello',[],mode,audience()).text)
 }
 for(const turn of h){
   log.append(node('article',turn.prompt,'mine'))
   const entry=show(name,turn.silent?'[Silence]':turn.text)
   const days=objects.find(o=>o.id==='cup').days
   const d=days?.[turn.morning]
   if(d){
    const note=node('details','','passage')
    note.append(node('summary','Simulated morning · Year '+d.year+', month '+d.month))
    note.ontoggle=()=>{if(note.open&&!note.querySelector('.diary'))note.append(diary(days,d.t))}
    entry.append(note)
   }
   const event=book.history[turn.focus]
   if(!event||turn.silent||!turn.voiced?.includes('event:'+turn.focus))continue
   const line=book.plan.findIndex(x=>['year','kind','actor','target'].every(k=>x[k]===event[k]))
   if(line<0||!book.final[line])continue
   const ref=node('details','','passage')
   ref.append(node('summary','Year '+event.year+' · Read the manuscript line'),node('blockquote',book.final[line]))
   entry.append(ref)
 }
 const partner=book.history.find(x=>x.actor!==x.target&&x.kind==='love')||book.history.find(x=>x.actor!==x.target)
 const person=(partner.actor===book.author?partner.target:partner.actor).split(' ')[0]
 const tips=writing?['A letter left unopened','Love after war','A chipped cup']:
  [h.length?(h.at(-1).silent?'Who is '+person+'?':h.at(-1).domestic&&!h.at(-1).voiced?.some(v=>v.startsWith('event:'))?'Why?':'What happened next?'):'Who is '+person+'?','What did you have for breakfast?','The letter']
 if(!writing&&h.at(-1)?.morning!=null){
   const probes=['Where did '+person+' sit?','What did the rim feel like?','What did you feel?','What did it taste like?']
   tips.splice(1,2,...probes.filter(p=>!h.some(x=>x.prompt===p)).slice(0,2))
 }
 $('tips').replaceChildren(...tips.map(t=>button(t,()=>ask(t))))
 log.scrollTop=log.scrollHeight
}
function diary(days,t){
 const box=node('div','','diary')
 const title=node('small','')
 const scale=node('div','','months')
 const ticks=node('div','','ticks')
 ticks.append(node('span','Year '+days[0].year),node('span','Year '+days.at(-1).year))
 const slider=node('input')
 slider.type='range'
 slider.min=0;slider.max=days.length-1;slider.value=t
 slider.setAttribute('aria-label','Explore simulated mornings')
 const notes=node('div','','notes')
 for(const d of days){
  const dot=node('i','',d.present?'together':d.lapse?'missed':'')
  dot.title='Year '+d.year+', month '+d.month
  scale.append(dot)
 }
 function update(){
  const d=days[Number(slider.value)]
  const date='Year '+d.year+' · Month '+d.month
  slider.setAttribute('aria-valuetext',date)
  title.textContent=date
  scale.querySelector('.current')?.classList.remove('current')
  scale.children[d.t].classList.add('current')
  const seat=d.present?d.guest+' · '+d.place:d.lapse?'Alone · second place set':'Alone'
  const touch={caught:'Chip against lip',turned:'Cup turned',smooth:'Smooth rim'}[d.touch]
  notes.replaceChildren(node('div',seat),node('div',d.dish+' · '+d.degrees+' °C · '+d.thermal),node('div',touch+' · '+d.feeling))
 }
 slider.oninput=update
 scale.onclick=e=>{
  if(e.target.tagName!=='I')return
  slider.value=Array.prototype.indexOf.call(scale.children,e.target)
  update()
 }
 box.append(node('small','240 simulated mornings'),scale,ticks,slider,node('div','Green · together    Rust · empty place','legend'),title,notes)
 update()
 return box
}

function inventory(){
 $('items').replaceChildren(...names.map(id=>{
  const el=button(id,()=>{selected=id;inventory()},selected===id)
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg')
  svg.setAttribute('viewBox','0 0 32 32')
  const path=document.createElementNS(svg.namespaceURI,'path')
  for(const [k,v] of Object.entries({d:draw[id],stroke:'currentColor','stroke-width':1.45,'stroke-linejoin':'round','stroke-linecap':'round',fill:'none'}))path.setAttribute(k,v)
  svg.append(path);el.prepend(svg);return el
 }))
 const o=objects.find(x=>x.id===selected)
 const rec=$('record')
 rec.replaceChildren(node('h3',labels[o.id]),node('small','Recall score · '+Math.round(100*o.score)+'%'),
   node('p',o.owners.join(' → ')),node('small',o.mine.length+' encounters · '+o.shared.length+' shared'))
 for(const t of o.shared.slice(-3))rec.append(node('p','Year '+t.year+' · '+t.partner+' · '+t.event.kind))
 if(o.days)rec.append(diary(o.days,thread().at(-1)?.morning??239))
 rec.append(button((mode==='compose'?'Write about':'Ask about')+' the '+o.id+' →',()=>{
   if(['books','page','notice','kept','society','river','hatch','tongues'].includes(mode))switchTo('chat')
   ask((mode==='compose'?'Write about':'Tell me about')+' the '+o.id+'.')
   if(innerWidth<1000)$('name').scrollIntoView({block:'start'})
 }))
}
function redraw(){
 const lives=data.lives[state.branch]
 $('audience').hidden=!['chat','page','notice','kept'].includes(mode)
 $('listener').replaceChildren(...audiences(book).map(id=>{
   const label=id==='visitor'?'A visitor':id==='child'?'A future child':id
   return new Option(label,id,false,id===state.listener)
 }))
 $('branch').selectedIndex=state.branch;$('date').textContent='Year '+book.year
 $('ages').replaceChildren(...['I','II','III','IV'].map((n,i)=>{
  const btn=button(n,()=>choose(i*4+state.index%4),Math.floor(state.index/4)===i)
  btn.title='Year '+lives[i*4].year;return btn
 }))
 const group=lives.map((b,i)=>({b,i})).filter(x=>x.b.year===book.year)
 $('people').replaceChildren(...group.map(({b,i})=>{
  const el=button(b.author.split(' ')[0],()=>choose(i),state.index===i)
  el.prepend(node('span',b.author[0],'avatar'));el.title=b.author;return el
 }))
 $('simulate').textContent='↻  Simulate keepsakes · '+state.seed
 conversation();inventory()
}
function switchTo(next){
 mode=next
 for(const b of document.querySelectorAll('nav button')){
  b.classList.toggle('on',b.dataset.mode===mode)
  b.setAttribute('aria-pressed',String(b.dataset.mode===mode))
 }
 $('prompt').value='';redraw()
}
const dialog=document.querySelector('dialog')
$('about').onclick=()=>dialog.showModal()
$('close').onclick=()=>dialog.close()
async function init(){
 const files=['lives','diction','grammar','weights','reader','spoken','context','dwell','links','interior','prose','attention','impact','patronage','testimony','complements','errata','readings']
 data=Object.fromEntries(await Promise.all(files.map(async k=>[k,await get(k)])))
 try{const saved=JSON.parse(localStorage.getItem(key));if(saved&&data.lives[saved.branch]?.[saved.index]&&saved.threads)state=saved}catch{}
 $('listener').onchange=()=>{
   state.listener=$('listener').value
   $('prompt').value=''
   choose(state.index)
 }
 $('branch').onchange=()=>{state.branch=$('branch').selectedIndex;choose(state.index)}
 $('simulate').onclick=()=>{state.seed++;choose(state.index)}
 $('clear').onclick=()=>{if(thread().length&&confirm('Clear this conversation on this device?')){thread().length=0;choose(state.index)}}
 $('reset').onclick=()=>{if(confirm('Erase all Living Library chats and local simulations?')){state={index:15,branch:0,seed:1,threads:{}};choose(15)}}
 for(const b of document.querySelectorAll('nav button'))b.onclick=()=>switchTo(b.dataset.mode)
 document.querySelector('form').onsubmit=e=>{e.preventDefault();ask($('prompt').value)}
 $('prompt').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();ask(e.target.value)}}
 const reading=new URLSearchParams(location.search).get('reading')
 choose(state.index)
 if(['kept','society','river','hatch','tongues'].includes(reading))switchTo(reading)
 $('prompt').disabled=$('send').disabled=false
 if('serviceWorker' in navigator){
  try{await navigator.serviceWorker.register('./offline.js',{scope:'./'});await navigator.serviceWorker.ready
  $('status').textContent='Offline library ready.'}catch{$('status').textContent='Offline cache unavailable.'}
 }
}
init().catch(err=>{$('name').textContent='Could not open the library. Reload to try again.';console.error(err)})
