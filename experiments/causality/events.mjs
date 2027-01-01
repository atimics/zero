// ZERO 115: scheduling is a replay input, never an RNG or model input.
import {createHash} from 'node:crypto'
import {createPress} from '../../docs/factions.mjs'
import {chronicle} from '../../docs/wyrm.mjs'
import {plan,typeset,print} from '../../docs/river.mjs'

export const VERSION='zero.asynchronous-library/v1'
const byId=(a,b)=>a.id<b.id?-1:a.id>b.id?1:0
const copy=x=>structuredClone(x)
export function canonical(value){
 if(Array.isArray(value))return '['+value.map(canonical).join(',')+']'
 if(value!==null&&typeof value==='object')
  return '{'+Object.keys(value).sort().map(k=>JSON.stringify(k)+':'+canonical(value[k])).join(',')+'}'
 return JSON.stringify(value)
}
export const hash=x=>createHash('sha256').update(canonical(x)).digest('hex')
const visible=({id,t,subject,verb,object,source,witness,side})=>({id,t,subject,verb,object,source,witness:!!witness,side})
const claimKey=c=>canonical([c.id,c.subject,c.verb,c.object])
const manuscript=b=>'book:'+b.year+':'+b.author
const publication=b=>'publish:'+manuscript(b)
const delivery=(a,b)=>'deliver:'+canonical([manuscript(a),manuscript(b)])

// The books' *original* slots are permanent identity keys for the inherited
// patronage/censorship RNG. Never sort or permute books to change schedule.
const hashes=(data,{version=VERSION,seed,books,facts,model,events,conflict})=>({
 initialHash:hash({seed,books,facts}),
 rulesHash:hash({version,model,events,conflict,
  decoder:{spoken:data.spoken,context:data.context,prose:data.prose,impact:data.impact,complements:data.complements}})
})
export function makeScenario(data,seed,model){
 if(!Number.isSafeInteger(seed)||seed<1)throw new Error('positive integer seed required')
 const books=copy(data.lives[0]), facts=chronicle(books,seed)
 if(books.length!==16||new Set(books.map(manuscript)).size!==16||
    books[0].author!=='Ansel Peverell'||books[4].author!=='Alma Peverell'||
    books[15].author!=='Mera Rillbank')throw new Error('fixed 16-writer experiment changed')
 const conflict={deliveryId:delivery(books[0],books[4]),publishId:publication(books[4]),
  source:manuscript(books[0]),recipient:manuscript(books[4])}
 const events=[]
 for(const [i,b] of books.entries()){
  const parents=[]
  // A cohort writes independently; previous-generation copy offers are explicit
  // events. All non-racing offers are settled before this manuscript's deadline.
  for(let j=0;j<i;j++){
   if(books[j].year>=b.year)continue
   const id=delivery(books[j],b)
   events.push({id,kind:'deliver',sender:j,recipient:i,parents:[publication(books[j])]})
   if(id!==conflict.deliveryId)parents.push(id)
  }
  events.push({id:publication(b),kind:'publish',writer:i,parents})
 }
 if(!events.some(e=>e.id===conflict.deliveryId))throw new Error('race missing')
 const scenario={books,facts,seed,model:copy(model),events,conflict}
 return {...scenario,...hashes(data,scenario)}
}

// The canonical linear extension intentionally places the race as consecutive
// actions. Its sibling changes ONLY the order of these two events.
export function schedules(scenario){
 const {events,conflict}=scenario
 const old=events.filter(e=>e.id!==conflict.deliveryId).map(e=>e.id)
 const at=old.indexOf(conflict.publishId)
 const before=old.slice();before.splice(at,0,conflict.deliveryId)
 const after=old.slice();after.splice(at+1,0,conflict.deliveryId)
 // Both first generation writers have no dependencies/resources in common.
 const independent=before.slice();[independent[0],independent[1]]=[independent[1],independent[0]]
 return {before,after,independent}
}

export function replay(data,scenario,order){
 const {books,facts,model,seed,events}=scenario
 // replay accepts the in-process makeScenario object, not an untrusted save.
 // Validate hashes to prevent inadvertent mutation of this frozen scenario.
 const expected=hashes(data,scenario)
 if(expected.initialHash!==scenario.initialHash||expected.rulesHash!==scenario.rulesHash)
  throw new Error('scenario fingerprint mismatch')
 const eventById=new Map(events.map(e=>[e.id,e]))
 if(eventById.size!==events.length)throw new Error('duplicate event identity')
 for(const e of events){
  if(e.kind==='deliver'){
   const a=books[e.sender],b=books[e.recipient]
   if(!a||!b||a.year>=b.year||e.id!==delivery(a,b)||
      canonical(e.parents)!==canonical([publication(a)]))throw new Error('invalid custody event')
  }else if(e.kind==='publish'){
   if(!books[e.writer]||e.id!==publication(books[e.writer]))throw new Error('invalid publication event')
   const expected=books.slice(0,e.writer).filter(a=>a.year<books[e.writer].year)
    .map(a=>delivery(a,books[e.writer])).filter(id=>id!==scenario.conflict.deliveryId)
   if(canonical(expected)!==canonical(e.parents))throw new Error('invalid publication parents')
  }else throw new Error('unknown event kind')
 }
 if(order.length!==events.length||new Set(order).size!==events.length)throw new Error('incomplete or repeated schedule')
 const done=new Set(), inbox=books.map(()=>[]), works=new Map(),receipts=[]
 const press=createPress(books,seed)
 for(const id of order){
  const e=eventById.get(id)
  if(!e||e.parents.some(p=>!done.has(p)))throw new Error('illegal schedule event '+id)
  if(e.kind==='deliver'){
   const source=works.get(manuscript(books[e.sender]))
   if(!source)throw new Error('source not published')
   const offered=press.shelf(e.recipient).find(x=>x.id===e.sender)
   let item=null
   if(offered){
    if(offered.text!==source.compositor.text)throw new Error('custody mismatch')
    item={id:source.id,author:source.author,year:source.year,text:offered.text,
     claims:offered.claims.map(({id,t,subject,verb,object,source,side})=>({id,t,subject,verb,object,source,side})),
     forbidden:offered.forbidden,via:offered.via,deliveryId:id}
    inbox[e.recipient].push(copy(item))
   }
   receipts.push({eventId:id,kind:'deliver',sender:source.id,recipient:manuscript(books[e.recipient]),
    copy:item,afterPublication:works.has(manuscript(books[e.recipient]))})
  }else{
   const i=e.writer,b=books[i],key=manuscript(b)
   const shelf=inbox[i].slice().sort(byId)
   // The policy can see its own witness/report status, not truth. Received
   // manuscripts only carry reported claims, never eyewitness grants.
   const local=facts[i].map(({truth,...rest})=>rest)
   const patron=press.audience(i)
   const observation={author:b.author,year:b.year,patron,notices:local.map(visible),received:copy(shelf)}
   const chosen=plan(local,patron,shelf,seed,b.author,model)
   const claims=chosen.map(x=>x.c)
   const text=print(typeset(data,claims,seed,b.author,shelf))
   const decision=press.publish(i,text,claims)
   const verification=claims.map(c=>({claim:visible(c),
    truth:facts[i].find(f=>claimKey(f)===claimKey(c))?.truth??null}))
   const policyInputHash=hash({local,patron,shelf,seed,author:b.author,model})
   const work={id:key,author:b.author,year:b.year,patron,observation,
    observationHash:hash(observation),policyInputHash,compositor:{text,evidence:claims.map(visible),press:decision},verification}
   works.set(key,work)
   receipts.push({eventId:id,kind:'publish',manuscriptId:key,observationHash:work.observationHash,policyInputHash,
    contentHash:hash(work.compositor),observedDeliveryIds:shelf.map(x=>x.deliveryId)})
  }
  done.add(id)
 }
 const archive=[...works.values()].sort(byId)
 return {order:copy(order),receipts,works:archive,archiveHash:hash(archive),
  traceHash:hash(receipts.slice().sort((a,b)=>a.eventId<b.eventId?-1:a.eventId>b.eventId?1:0)),
  finalCustodyHash:hash(inbox.map(xs=>xs.slice().sort(byId)))}
}

export function runPaired(data,{seed=1,model,includeIndependent=true}={}){
 const scenario=makeScenario(data,seed,model)
 const paths=schedules(scenario)
 const runs=Object.entries(paths).filter(([label])=>includeIndependent||label!=='independent')
  .map(([label,order])=>({label,...replay(data,scenario,order)}))
 return {schema:VERSION,seed,initialHash:scenario.initialHash,rulesHash:scenario.rulesHash,
  conflict:scenario.conflict,events:scenario.events,schedules:runs}
}

export function compare(pair){
 const [a,b,c]=pair.schedules
 const changed=a.works.filter((w,i)=>w.observationHash!==b.works[i].observationHash)
 const textChanged=a.works.filter((w,i)=>w.compositor.text!==b.works[i].compositor.text)
 const contentChanged=a.works.filter((w,i)=>hash(w.compositor)!==hash(b.works[i].compositor))
 const aReceipt=a.receipts.find(r=>r.eventId===pair.conflict.deliveryId)
 const bReceipt=b.receipts.find(r=>r.eventId===pair.conflict.deliveryId)
 const recipient=a.works.find(w=>w.id===pair.conflict.recipient)
 const meta={sourceCopyAvailable:!!aReceipt.copy,matchingCopy:hash(aReceipt.copy)===hash(bReceipt.copy),
  beforeObserved:recipient.observation.received.some(r=>r.deliveryId===pair.conflict.deliveryId),
  afterObserved:b.works.find(w=>w.id===recipient.id).observation.received.some(r=>r.deliveryId===pair.conflict.deliveryId),
  changedObservations:changed.map(w=>w.id),changedTexts:textChanged.map(w=>w.id),
  changedCompositor:contentChanged.map(w=>w.id),
  independentConverges:c?c.archiveHash===a.archiveHash&&c.finalCustodyHash===a.finalCustodyHash&&c.traceHash===a.traceHash:null}
 return meta
}
