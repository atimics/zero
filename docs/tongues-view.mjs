import {manuscripts} from './tongues.mjs'
const names={dragon:'The dragon',ember:'Ember priests',goblin:'Ashkeepers',tide:'Tide sisters'}
const el=(tag,text='',cls='')=>{
 const n=document.createElement(tag)
 n.textContent=text
 n.className=cls
 return n
}
let cache,voice='dragon'
export function tonguesView(log,data,{seed,index}){
 const generation=Math.floor(index/4)
 if(cache?.seed!==seed)cache={seed,editions:data.lives.map(b=>manuscripts(data,b,seed))}
 const years=cache.editions.map(e=>e[generation])
 const title=years[0].voices[voice].term.word
 const tabs=el('div','','hatch-tabs'),spread=el('div','','spread press tongues')
 log.append(tabs,el('div','One word · '+title.toUpperCase()+' · Choose a meaning before opening the last line.','press-intro'),spread)
 function draw(){
  for(const b of tabs.children)b.setAttribute('aria-pressed',String(b.value===voice))
  spread.replaceChildren()
  for(const [j,y] of years.entries()){
   const {paper,term,body,line,history}=y.voices[voice]
   const b=data.readings.find(b=>b.id===paper.record.source)
   const leaf=el('div','','folio')
   leaf.append(el('small',j?'II · Early discovery':'I · Original history'),el('h3',names[voice]))
   for(const p of body.split('\n\n'))leaf.append(el('p',p))
   const question=el('div','','choice'),answer=el('div','','verse')
   const options=[...new Set([term.sense,term.guess,term.baseline,...Object.values(y.voices).map(x=>x.term.sense),...term.lexicon.map(x=>x.sense)].filter(Boolean))].slice(0,4).sort()
   const info=el('div','','marginal')
   function show(guess){
    question.replaceChildren(el('small',guess?'Your reading · '+guess:'The last line'))
    answer.textContent=line
    const who=generation===3?'Mera':'Family reader'
    question.append(el('div',who+' · '+(term.guess??'No earlier notes')+'   ·   Local sense · '+term.sense))
    if(term.previous)question.append(el('div','Previous generation · '+term.previous))
    if(term.borrowed)question.append(el('div','Borrowed from '+names[term.borrowed]))
   }
   for(const option of [...options,null]){
    const pick=el('button',option??'Reveal')
    pick.onclick=()=>show(option)
    question.append(pick)
   }
   const notes=el('details')
   notes.append(el('summary','Follow the book'))
   for(const m of history)notes.append(el('div',m.year+' · '+names[m.reader]+' · '+m.word+' → '+m.sense))
   notes.append(el('div','Next keeper · '+names[paper.route[1]]))
   info.append(el('small','Reading · '+b.author),el('cite',b.title),notes)
   leaf.append(answer,question,info)
   spread.append(leaf)
  }
 }
 for(const [k,v] of Object.entries(names)){
  const b=el('button',v)
  b.value=k
  b.onclick=()=>{voice=k;draw()}
  tabs.append(b)
 }
 draw()
 const books=el('details')
 books.append(el('summary',data.readings.length+' volumes in circulation'))
 for(const b of data.readings)books.append(el('div',b.title+' · '+b.author))
 log.append(books)
}
