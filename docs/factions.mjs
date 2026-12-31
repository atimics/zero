import {stream} from './table.mjs'

const publics=['crown','ember','tide','goblin']
const lexicon={
 crown:'crown king seal tax tribute charter land guard guards law gold coin tithe clerk',
 ember:'dragon ember fire flame smoke ash ashes coal bell shrine blood scale scales burned',
 tide:'tide river water sea salt moon rain mist boat drowned flood reed shore well',
 goblin:'goblin goblins grain bread child children rope tunnel iron chain door names hands'
}
const tastes=publics.map(f=>new Set(lexicon[f].split(' ')))
const rivals={crown:'goblin',goblin:'crown',ember:'tide',tide:'ember'}
const clamp=x=>Math.max(-1,Math.min(1,x))
const words=s=>s.toLowerCase().match(/[a-z]+/g)??[]
const sum=a=>a.reduce((s,x)=>s+x,0)

// Each cohort has four patrons. Equal seeds give equal opportunities even
// when an earlier book disappears or a different faction confiscates it.
export function createPress(books,seed,{censor=true}={}){
 const draw=(...keys)=>stream([seed,'folio',...keys].join('|'))()
 const archive=[]
 const patrons=books.map((_,i)=>{
  const g=Math.floor(i/4)
  return publics.slice().sort((a,b)=>draw('patron',g,a)-draw('patron',g,b))[i%4]
 })
 function audience(i){return patrons[i]}
 function shelf(i){
  const access=[]
  for(const book of archive){
   if(book.id>=i||book.year>books[i].year)continue
   const age=Math.floor(i/4)-Math.floor(book.id/4)
   for(const f of book.routes){
    const same=audience(i)===f
    const chance=book.forbidden?(same?.83:.14):(same?.96:.35)
    if(draw('loan',book.id,i,f)>=chance)continue
    // An archive lost before this generation cannot reappear later.
    let intact=true
    for(let k=1;k<=age;k++){
     if(draw('survival',book.id,k,f)>(book.forbidden?.74:.86)){intact=false;break}
    }
    if(!intact)continue
    const {id,author,year,text,claims,forbidden}=book
    access.push({id,author,year,text,claims:claims.map(c=>({...c})),forbidden,via:f})
    break
   }
  }
  return access
 }
 function preview(i,text,claims=[]){
  const tokens=words(text),vocab=new Set(tokens),events=[]
  if(!tokens.length)return {popularity:0,forbidden:false,events,underground:0}
  const sentences=Math.max(1,text.split(/[.!?]+/).filter(s=>s.trim()).length)
  const length=tokens.length/sentences
  const variety=vocab.size/tokens.length
  const topics=new Set(claims.map(c=>c.source)).size
  const style=[Math.min(1,topics/5),1-variety,Math.min(1,length/12),Math.min(1,6/length)]
  // Risk denotes public exposure, not veracity. An inflammatory lie is
  // liable to the same punishment as identical witnessed testimony.
  const risks=claims.map(c=>Math.max(0,clamp(c.risk??0)))
  const exposure=censor?1-Math.exp(-.12*sum(risks.map(r=>r*r))):0
  const forbidden=censor&&draw('writ',i)<exposure
  let underground=0,popularity=0
  for(const [j,faction] of publics.entries()){
   const affinity=sum(claims.map(c=>c.side===faction?1:c.side===rivals[faction]?-1:0))
   const vocabulary=[...vocab].filter(w=>tastes[j].has(w)).length
   const appeal=.55*Math.tanh(affinity/2)+.29*Math.min(1,vocabulary/3)+
    .25*style[j]+.2*variety+.14*draw('reader',i,faction)-.34
   const official=faction==='crown'
   const penalty=forbidden?(official?.88:.21):0
   const delta=clamp(appeal-penalty-(official?.52:.1)*exposure)
   const copies=draw('scribe',i,faction)
   let action
   if(forbidden){
    if(official)action='ban'
    else if(copies<.24+.55*appeal+(faction==='goblin'?.17:0)){
     action='smuggle'
     underground++
    }else action='reject'
   }else action=copies<.33+.62*appeal?'copy':delta<0?'reject':'read'
   events.push({faction,action,delta})
   popularity+=delta*(faction===audience(i)?.46:.18)
  }
  return {popularity:clamp(popularity),forbidden,events,underground}
 }
 function publish(i,text,claims=[]){
  const result=preview(i,text,claims)
  if(!result.events.length)return result
  const routes=result.events.filter(e=>['smuggle','copy'].includes(e.action)).map(e=>e.faction)
  // Preserve reported claims only. Neither private evidence nor truth
  // labels travel with the manuscript.
  const visible=claims.map(({id,t,subject,verb,object,source,side,risk})=>
   ({id,t,subject,verb,object,source,side,risk}))
  const {author,year}=books[i]
  archive.push({id:i,author,year,text,claims:visible,forbidden:result.forbidden,routes})
  return result
 }
 return {audience,shelf,preview,publish}
}
