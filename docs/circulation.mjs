import {stream} from './table.mjs'

const clamp=x=>Math.max(-1,Math.min(1,x))
const words=text=>text.toLowerCase().match(/[a-z]+/g)??[]
const kin=b=>b.author.split(' ').at(-1)
const feelings={love:.4,marriage:.35,faith:.16,peace:.45,mercy:.45,trust:.28,
 war:-.65,blood:-.55,exile:-.3,doubt:-.31}
const cues={
 care:'love loved forgive forgave forgiven tender gentle mercy peace trust trusted kept save saved share shared gave held hold mend mended sewed warm hands hand child together home',
 harm:'war fought hurt wounded wound blood enemy hate hated bitter curse cursed blame betrayed killed exile fled fear',
 secret:'hid hide hidden secret buried silence silent locked letter letters truth closed chest evidence seal sealed stole lie lied',
 loss:'alone lost left empty cold gone untouched death dead sold hunger hungry worn tears wept needed broke grief',
 detail:'pillow book cup bowl spoon wood knife milk oats bread brush shawl scarf quilt blanket paper linen seam thread table candle ribbon purse apron basket bed towel wool cloth ink'
}
const lexicon=Object.entries(cues).map(([k,v])=>[k,v.split(' ')])
function perceive(vocab){
 return Object.fromEntries(lexicon.map(([k,list])=>[
  k,Math.min(1,list.filter(w=>vocab.has(w)).length/2)
 ]))
}

export function createSociety(books,seed){
 const ledger=[],issues=books.map(()=>0),stack=books.map(()=>new Map())
 const ties=new Map(),barred=new Set()
 const cohorts=books.map(b=>books.flatMap((p,j)=>b.year===p.year?[j]:[]))
 const prior=books.map(b=>books.findLastIndex(p=>kin(p)===kin(b)&&p.year<b.year))
 const names=books.map(b=>b.author.split(' ')[0].toLowerCase())
 const draw=(...keys)=>stream([seed,'press',...keys].join('|'))()
 function trust(i,j){
  const key=i+':'+j
  if(!ties.has(key)){
   let value=.18*(draw('affinity',i,j)-.5)
   for(const e of books[i].history){
    if(e.year<=books[i].year&&[e.actor,e.target].includes(books[j].author))
     value=clamp(value*.78+(feelings[e.kind]??0))
   }
   ties.set(key,value)
  }
  return ties.get(key)
 }
 // Resolve only ancestors of the requesting reader. A borrowed copy dies
 // with its reader. A duplicated copy can outlive a lost original.
 function holdings(i){
  const own=new Map(stack[i]),p=prior[i]
  if(p>=0)for(const [id,copy] of holdings(p)){
   if(!copy.copied||own.has(id))continue
   const chance=copy.original ? .94 : .78
   if(draw('survive',i,id)<chance)
    own.set(id,{...copy,original:false,via:books[p].author,inherited:true})
  }
  return own
 }
 function shelf(i){
  return [...holdings(i).values()].map(copy=>({...copy}))
 }
 function publish(i,text){
  const events=[],vocab=new Set(words(text))
  if(!vocab.size)return {reward:0,events}
  const {author,year}=books[i],id=i+'-'+issues[i]++
  const book={id,author,year,text}
  stack[i].set(id,{...book,via:author,original:true,copied:true,inherited:false})
  const {care,harm,secret,loss,detail}=perceive(vocab)
  const seen=new Set([i])
  let via=i,utility=0
  while(true){
   const possible=cohorts[i].filter(j=>!seen.has(j)&&!barred.has(j+':'+i)&&!barred.has(j+':'+via))
   if(!possible.length)break
   const address=j=>Number(vocab.has(names[j]))+.52*trust(via,j)+.22*trust(j,via)+.16*draw('route',id,j)
   const j=possible.reduce((a,b)=>address(a)>=address(b)?a:b)
   seen.add(j)
   const reader=books[j].author,mentioned=vocab.has(names[j])
   const past=trust(j,i),friend=via===i?0:trust(j,via)
   const echo=new Set()
   for(const copy of holdings(j).values())if(copy.author!==author)
    for(const w of words(copy.text))if(w.length>=5&&vocab.has(w))echo.add(w)
   const familiarity=Math.min(1,echo.size/4)
   const threatened=mentioned||books[j].dispute
   const candor=secret*(threatened?-.39:.13)
   const distress=harm*(mentioned ? .63 : .29)
   const empathy=loss*(books[j].estate<7 ? .31 : .12)
   const warmth=care*(.36+.18*draw('patience',j))
   const change=warmth+empathy+candor-distress+.1*detail+.13*familiarity+.1*friend-.12
   const after=clamp(past+change),delta=after-past
   ties.set(j+':'+i,after)
   const refuses=after<-.42&&change<0
   const seals=!refuses&&threatened&&secret>0&&change<.08
   const peace=past<0&&after>=0
   const copied=!refuses&&!seals&&draw('copy',id,j)<.22+.24*detail+.19*after+.17*familiarity+.10*loss
   const lends=!refuses&&!seals&&seen.size<cohorts[i].length&&
    draw('lend',id,j)<.49+.27*after+.19*detail+.1*friend
   if(refuses)barred.add(j+':'+i)
   if(peace){
    barred.delete(i+':'+j)
    ties.set(i+':'+j,clamp(trust(i,j)+.22))
   }
   if(!refuses)stack[j].set(id,{...book,via:books[via].author,original:false,copied,inherited:false,sealed:seals})
   const action=refuses?'ostracize':seals?'conceal':peace?'reconcile':copied?'copy':lends?'lend':'read'
   const event={id,author,reader,year,via:books[via].author,action,delta,before:past,after,copied,lent:lends}
   ledger.push(event)
   events.push(event)
   utility+=delta+.23*Number(copied)+.22*Number(peace)-.25*Number(refuses)-.12*Number(seals)
   if(!lends)break
   via=j
  }
  return {reward:Math.tanh(utility),events}
 }
 return {publish,shelf,ledger}
}
