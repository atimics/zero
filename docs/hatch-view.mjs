import {edition} from './hatch.mjs'
const el=(tag,text='',cls='')=>{
 const n=document.createElement(tag)
 n.className=cls
 n.textContent=text
 return n
}
const names={dragon:'The dragon',ember:'The Ember cult',tide:'The Tide sisters',goblin:'The Ashkeepers',notice:'Corrections'}
let last,voice='dragon'
export function hatchView(log,data,{seed,index}){
 if(last?.seed!==seed)last={seed,editions:data.lives.map(b=>edition(data,b,seed))}
 const tabs=el('div','','hatch-tabs'),spread=el('div','','spread press river hatch')
 log.append(tabs,spread)
 const draw=()=>{
  for(const b of tabs.children)b.setAttribute('aria-pressed',String(b.value===voice))
  spread.replaceChildren()
  for(const [j,ed] of last.editions.entries()){
   const a=ed.notices[index],{texts,state:s}=ed.years.find(y=>y.year===a.year)
   const leaf=el('div','','folio')
   leaf.append(el('small',j?'II · Early discovery':'I · Original history'))
   const notice=voice==='notice',c=a.review
   leaf.append(el('h3',notice?a.author:names[voice]))
   if(notice)leaf.append(el('div',a.published?'Correction issued':!c?'No Crown rescue claim':!c.candidate?'No rival account':'Correction withheld','writ'))
   const text=notice?a.text:texts[voice]
   if(text)for(const p of text.split('\n\n'))leaf.append(el('p',p))
   const info=el('div','','marginal')
   if(!notice){
    info.append(el('small',s.hatch?'A shell broke':'No hatch this generation'))
    const facts={
     dragon:['Age '+s.age,'Young at the roost · '+s.brood,'Unpaid rations · '+s.debt],
     ember:['Congregation · '+s.ember,'Schisms to date · '+s.emberSchisms],
     tide:['Congregation · '+s.tide,'Schisms to date · '+s.tideSchisms],
     goblin:['Keepers · '+s.keeper,'Shelves remaining · '+s.shelves,'Passage '+(s.rights?'registered':'contested')]
    }
    for(const fact of facts[voice])info.append(el('div',fact))
   }else if(c){
    info.append(el('small','Previously credited · '+c.original))
    for(const p of c.sources)info.append(el('div',p.name+' → '+p.subject+(p.witness?' · witness':'')))
    if(c.candidate)info.append(el('div','Cost of retraction · '+c.cost.toFixed(3)))
    const audit=el('details')
    audit.append(el('summary','Check the rescue'),el('div','Actual rescuers · '+c.truth))
    info.append(audit)
   }
   leaf.append(info)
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
}
