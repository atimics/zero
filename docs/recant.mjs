import {stream} from './table.mjs'

// An erratum is possible only if the author actually printed the official
// rescue account. Compare names on accessible records before any audit.
// A loose leaf from an older flood may be catalogued with current papers.
export function caseFor(books,seed,i,work,cycles){
 const printed=work.evidence.find(p=>p.verb==='rescued'&&p.side==='crown')
 if(!printed)return null
 const {year,author}=books[i],original=printed.subject
 const g=cycles.findIndex(p=>p.year===year)
 const draw=k=>stream([seed,year,author,'erratum',k].join('|'))()
 const sources=[]
 function read(cycle,faction,loose){
  const claim=cycle.voices[faction].find(p=>p.verb==='rescued')
  if(!claim)return
  const {subject,side,witness}=claim
  const name=loose?'Undated '+faction+' leaf':faction+' · '+cycle.year
  sources.push({name,faction,subject,side,witness,loose})
 }
 for(const f of ['dragon','ember','tide','goblin']){
  const access=work.patron===f||work.read.some(b=>b.via===f)
  if(draw(f)<(access?.91:.62))read(cycles[g],f,false)
 }
 if(g>0&&draw('leaf')<.47){
  const old=cycles[Math.floor(g*draw('index'))]
  read(old,draw('owner')<.5?'tide':'goblin',true)
 }
 const votes=new Map()
 for(const p of sources){
  if(p.side==='crown'||p.subject===original)continue
  const weight=(p.witness?2:1)*(p.loose?.6:1)
  votes.set(p.subject,(votes.get(p.subject)??0)+weight)
 }
 const candidate=[...votes].sort((a,b)=>b[1]-a[1])[0]?.[0]??null
 const support=sources.filter(p=>p.subject===candidate)
 const side=support[0]?.side??null
 // Reputational stakes are in utility units. Recanting a widely copied
 // edition carries a larger loss, especially under Crown patronage.
 const copies=work.events.filter(e=>e.action==='copy'||e.action==='smuggle').length
 const cost=.09+.09*copies+.34*Number(work.patron==='crown')+.42*draw('pressure')
 const x={bias:1,cost,attested:+support.some(p=>p.witness&&!p.loose),
  undatedOnly:+support.every(p=>p.loose),agreement:support.length/4,
  split:+(votes.size>1),official:sources.filter(p=>p.side==='crown').length/4}
 // Only the simulated auditor can see the river outcome.
 const truth=cycles[g].state.rescuer
 const correct=candidate===truth
 const reward=candidate?(correct?1:-1)-cost:0
 return {author,year,original,candidate,side,truth,correct,cost,sources,x,reward}
}

const value=(model,x)=>Object.entries(x).reduce((s,[k,v])=>s+(model[k]??0)*v,0)
export function learn(model,c){
 if(!c?.candidate)return
 const delta=c.reward-value(model,c.x)
 for(const [k,v] of Object.entries(c.x))model[k]=(model[k]??0)+.075*delta*v
}
export function decide(model,c){
 return !!c?.candidate&&value(model,c.x)>0
}

// Feed the same role decoder as the main edition. Reading a testimony
// is a personal experience, the rescue it describes remains secondhand.
export function correction(c){
 if(!c?.candidate)return []
 const claims=[]
 const add=(t,subject,verb,object,source,witness,truth,side,risk)=>{
  claims.push({subject,verb,object,source,witness,truth,t,side,risk,
   weight:.6+.4*risk,id:[c.year,c.author,'erratum',t,subject].join(':')})
 }
 const stake=Math.min(1,c.cost)
 add(236,'I','withdrew','my account of the rescue','archive',true,true,c.side,stake)
 add(237,c.candidate,'rescued','the stranded children','river',false,c.correct,c.side,.76)
 // Report the reputational charge, not loss of office or of a patron.
 add(238,'I','lost',stake>.7?'much of my standing':stake>.35?'some of my standing':
  'a little of my standing','patronage',true,true,'neutral',stake)
 add(233,'I','credited',c.original,'archive',true,true,'crown',.09)
 for(const p of c.sources){
  const artifact=p.loose?'an undated leaf':{
   dragon:'the dragon’s account',goblin:'the goblin record',
   tide:'the river chronicle',ember:'the Ember testimony'
  }[p.faction]
  // The reader can verify what a record says even when its allegation
  // is false. Attribution is distinct from firsthand knowledge of rescue.
  add(p.loose?235:234,artifact,p.witness?'named':'credited',p.subject,
   'archive',true,true,p.side,p.side==='crown'?.09:.66)
 }
 return claims
}
