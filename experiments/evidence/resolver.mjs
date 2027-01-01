// Witness-scoped evidence packets. Host authority is explicit; this module
// never signs or authenticates arbitrary JSON and never executes model prose.
import {hash,canonical} from '../causality/events.mjs'
import {adaptActorObservation} from '../causality/crownless_adapter.mjs'

const authorities=new WeakMap(),packets=new WeakMap(),requests=new WeakMap()
const STATUS=['verified','witnessed','reported','own-action','custody']
const ADDRESS='ABCDEFGHIJKLMNOPQRSTUVW'.split('') // X reserved for abstain
const check=(condition,message)=>{if(!condition)throw new TypeError(message)}
const exact=(x,keys)=>x&&typeof x==='object'&&!Array.isArray(x)&&
 Object.keys(x).length===keys.length&&keys.every(k=>Object.hasOwn(x,k))
const scalar=x=>typeof x==='string'||typeof x==='boolean'||Number.isSafeInteger(x)
const text=x=>typeof x==='string'&&x.length>0&&!/[\u0000-\u001f\u007f]/.test(x)
const digest=x=>typeof x==='string'&&/^[0-9a-f]{64}$/.test(x)
const compare=(a,b)=>a<b?-1:a>b?1:0
const byKey=(a,b)=>compare(a.key,b.key)
const safeCopy=x=>structuredClone(x)
function freeze(value){
 if(value&&typeof value==='object'&&!Object.isFrozen(value)){
  Object.values(value).forEach(freeze)
  Object.freeze(value)
 }
 return value
}
function assertAuthority(sourceHash,trustedHash,label){
 check(digest(trustedHash)&&sourceHash===trustedHash,'source authority mismatch: '+label)
}
function makeAuthority({actor,domain,sourceHash,sourceScope,records}){
 const seen=new Set()
 for(const r of records){
  check(text(r.key)&&text(r.topic)&&text(r.kind)&&STATUS.includes(r.status),'invalid evidence record')
  check(!seen.has(r.key),'duplicate evidence record: '+r.key)
  seen.add(r.key)
  check(r.fields&&Object.keys(r.fields).length>0&&Object.entries(r.fields).every(([k,v])=>/^[a-z][a-zA-Z0-9]*$/.test(k)&&scalar(v)),'invalid typed fields')
  check(r.provenance&&Array.isArray(r.provenance.receiptIds)&&r.provenance.receiptIds.length>0&&r.provenance.receiptIds.every(text),'receipt provenance required')
 }
 const clean=freeze(safeCopy(records).sort(byKey))
 const authority=freeze({schema:'zero.evidence.authority/v1',actor,domain,
  sourceHash,scopeHash:hash({sourceHash,sourceScope,actor,domain})})
 authorities.set(authority,{records:clean,sourceScope:freeze(safeCopy(sourceScope))})
 return authority
}

// The expected hash MUST come independently from the trusted canonical
// Crownless replaying host, not from the model or the payload being checked.
export function crownlessAuthority(actorPacket,{trustedActorPacketHash}={}){
 const adapted=adaptActorObservation(actorPacket)
 assertAuthority(adapted.provenance.actorPacketHash,trustedActorPacketHash,'actor packet')
 const records=[]
 for(const [ordinal,receipt] of actorPacket.observations.entries()){
  let kind,status,fields
  if(receipt.kind==='claim-received'){
   kind='allegation';status='reported';fields={source:receipt.source,claim:receipt.claim}
  }else if(receipt.kind==='ledger-received'){
   kind='ledger';status='verified'
   const {act,lair,dead,rule}=receipt.record
   fields={source:receipt.source,act,lair,dead,rule}
  }else{
   kind='ruling';status='own-action';fields={policy:receipt.policy}
  }
  // Receipt IDs contain branch/campaign metadata. Semantic alias keys do not.
  records.push({key:hash(['hearing',receipt.kind,receipt.tick,fields]),topic:'hearing',
   kind,status,fields,tick:receipt.tick,provenance:{receiptIds:[receipt.id],
    sourceId:receipt.record?.sourceId??null,witness:receipt.witness,receiptOrdinal:ordinal,receivedTick:receipt.tick}})
 }
 return makeAuthority({actor:actorPacket.actor,domain:'crownless-hearing',sourceHash:trustedActorPacketHash,
  sourceScope:{campaign:actorPacket.campaign,branch:actorPacket.branch,generationKey:actorPacket.generationKey},records})
}

const claimKey=c=>hash([c.id,c.t,c.subject,c.verb,c.object,c.source,c.side])
const claimFields=c=>({subject:c.subject,verb:c.verb,object:c.object,source:c.source,side:c.side})
function validClaim(c,witness){
 const keys=['id','t','subject','verb','object','source','side']
 if(witness)keys.push('witness')
 return exact(c,keys)&&text(c.id)&&Number.isSafeInteger(c.t)&&c.t>=0&&
  ['subject','verb','object','source','side'].every(k=>text(c[k]))&&(!witness||typeof c.witness==='boolean')
}
const receiptHash=receipts=>hash(receipts.slice().sort((a,b)=>compare(a.eventId,b.eventId)))

// Same contract as replay(): canonical in-process schedule result, not a
// save importer. The trusted host must supply the independently retained
// archive and trace fingerprints. Reconcile the actual receipt chain in order.
export function literaryAuthority(run,manuscriptId,{trustedArchiveHash,trustedTraceHash,trustedOrderHash}={}){
 check(Array.isArray(run?.works)&&Array.isArray(run.receipts)&&Array.isArray(run.order)&&text(manuscriptId),'canonical schedule run required')
 assertAuthority(hash(run.works),trustedArchiveHash,'archive')
 assertAuthority(receiptHash(run.receipts),trustedTraceHash,'trace')
 assertAuthority(hash(run.order),trustedOrderHash,'ordered schedule')
 check(run.archiveHash===trustedArchiveHash&&run.traceHash===trustedTraceHash,'schedule fingerprints inconsistent')
 check(canonical(run.receipts.map(r=>r.eventId))===canonical(run.order),'receipt order inconsistent with trusted schedule')
 check(new Set(run.works.map(w=>w.id)).size===run.works.length,'duplicate manuscript')
 check(new Set(run.receipts.map(r=>r.eventId)).size===run.receipts.length,'duplicate event')
 const w=run.works.find(b=>b.id===manuscriptId)
 check(w&&text(w.author)&&Number.isSafeInteger(w.year),'writer missing')
 const obs=w.observation
 check(exact(obs,['author','year','patron','notices','received'])&&obs.author===w.author&&obs.year===w.year&&
  Array.isArray(obs.notices)&&Array.isArray(obs.received)&&hash(obs)===w.observationHash,'writer observation mismatch')
 const publish=run.receipts.findIndex(r=>r.kind==='publish'&&r.manuscriptId===w.id)
 check(publish>=0,'writer has no publication receipt')
 const pr=run.receipts[publish]
 check(pr.observationHash===w.observationHash&&Array.isArray(pr.observedDeliveryIds),'publication receipt mismatch')
 const receivedIds=obs.received.map(x=>x.deliveryId)
 check(new Set(receivedIds).size===receivedIds.length,'duplicate receipt')
 check(canonical(receivedIds)===canonical(pr.observedDeliveryIds),'publication custody mismatch')
 const preceding=run.receipts.slice(0,publish).filter(r=>r.kind==='deliver'&&r.recipient===w.id)
 check(preceding.every(r=>r.afterPublication===false),'delivery chronology inconsistent')
 // The observation shelf is canonically sorted by manuscript ID. Its set of
 // successful deliveries must nevertheless equal every actual earlier receipt.
 const arrived=preceding.filter(r=>r.copy!==null).map(r=>r.eventId).sort(compare)
 check(canonical(receivedIds.slice().sort(compare))===canonical(arrived),'missing or extra successful delivery')
 const records=[]
 const seenNotices=new Set()
 for(const [ordinal,c] of obs.notices.entries()){
  check(validClaim(c,true),'invalid local notice')
  const key=claimKey(c)
  check(!seenNotices.has(key),'duplicate local notice')
  seenNotices.add(key)
  records.push({key:'notice:'+key,topic:'incident:'+c.id,kind:'notice',
   status:c.witness?'witnessed':'reported',fields:claimFields(c),tick:w.year*1000+c.t,
   provenance:{receiptIds:[pr.eventId],observationDigest:key,eventId:c.id,witnessed:c.witness,observationOrdinal:ordinal,publicationOrdinal:publish}})
 }
 for(const copy of obs.received){
  check(exact(copy,['id','author','year','text','claims','forbidden','via','deliveryId'])&&
   Number.isSafeInteger(copy.year)&&copy.year<w.year&&text(copy.author)&&typeof copy.text==='string'&&
   Array.isArray(copy.claims)&&typeof copy.forbidden==='boolean'&&text(copy.via),'invalid/future document')
  const at=run.receipts.findIndex(r=>r.eventId===copy.deliveryId)
  check(at>=0&&at<publish,'document received after publication')
  const delivered=run.receipts[at]
  const source=run.works.find(b=>b.id===copy.id)
  const sourcePub=run.receipts.findIndex(r=>r.kind==='publish'&&r.manuscriptId===copy.id)
  check(delivered.kind==='deliver'&&delivered.recipient===w.id&&delivered.sender===copy.id&&
   delivered.afterPublication===false&&canonical(delivered.copy)===canonical(copy)&&source&&sourcePub>=0&&
   sourcePub<at&&source.author===copy.author&&source.year===copy.year&&
   source.compositor.text===copy.text&&run.receipts[sourcePub].contentHash===hash(source.compositor),'document provenance/custody mismatch')
  check(source.compositor.press.forbidden===copy.forbidden&&source.compositor.press.events.some(e=>
   e.faction===copy.via&&e.action===(copy.forbidden?'smuggle':'copy')),'invalid document circulation route')
  const exported=source.compositor.evidence.map(({witness,...claim})=>claim)
  check(canonical(exported)===canonical(copy.claims),'document reported claim mismatch')
  const documentKey='document:'+hash([copy.id,copy.author,copy.year,copy.via,copy.text])
  // A documentary text is received evidence; its claims stay reports. Excerpt
  // is an exact prefix, never a generated summary or a promoted world fact.
  records.push({key:documentKey,topic:'document:'+copy.id,kind:'manuscript',status:'custody',
   fields:{author:copy.author,year:copy.year,route:copy.via,forbidden:copy.forbidden,
    excerpt:Array.from(copy.text).slice(0,160).join('')},tick:copy.year*1000,
   provenance:{receiptIds:[copy.deliveryId,run.receipts[sourcePub].eventId],documentId:copy.id,textCanonicalHash:hash(copy.text),receiptOrdinal:at,publicationOrdinal:publish}})
  const seenClaims=new Set()
  for(const c of copy.claims){
   check(validClaim(c,false),'invalid manuscript claim or leaked witness label')
   const ck=claimKey(c)
   check(!seenClaims.has(ck),'duplicate claim in manuscript')
   seenClaims.add(ck)
   records.push({key:'reported:'+hash([documentKey,ck]),topic:'incident:'+c.id,
    kind:'notice',status:'reported',fields:claimFields(c),tick:copy.year*1000+c.t,
    provenance:{receiptIds:[copy.deliveryId,run.receipts[sourcePub].eventId],documentId:copy.id,eventId:c.id,witnessed:false,receiptOrdinal:at,publicationOrdinal:publish}})
  }
 }
 const sourceHash=hash({archive:trustedArchiveHash,trace:trustedTraceHash,order:trustedOrderHash,manuscriptId,observationHash:w.observationHash})
 return makeAuthority({actor:w.author,domain:'zero-literary',sourceHash,
  sourceScope:{archiveHash:trustedArchiveHash,traceHash:trustedTraceHash,orderHash:trustedOrderHash,manuscriptId,publicationId:pr.eventId},records})
}

function shuffled(values,seed,label){
 const result=values.slice()
 for(let i=result.length-1;i>0;i--){
  const j=Number(BigInt('0x'+hash([seed,label,i]).slice(0,16))%BigInt(i+1))
  ;[result[i],result[j]]=[result[j],result[i]]
 }
 return result
}
function rank(r,focus){
 if(!focus)return 0
 const words=Object.values(r.fields).join(' ').toLowerCase()
 const terms=focus.keywords??[]
 return Number(r.kind===focus.kind)*10+Number(Object.hasOwn(r.fields,focus.field??''))*5+
  terms.filter(term=>words.includes(term.toLowerCase())).length
}
const visibleRow=(record,slot,topic)=>({slot,topic,kind:record.kind,status:record.status,fields:record.fields})
function context(shape,rows,omitted){
 return {schema:'zero.evidence.context/v1',actor:shape.actor,domain:shape.domain,
  slots:rows.slice().sort((a,b)=>compare(a.slot,b.slot)),omitted}
}
const size=x=>Buffer.byteLength(canonical(x),'utf8')

// Deterministic bounded packet. Authority and sidecar are never model inputs.
// Caller may request compact A-D and m/n/p/q aliases for training fixtures.
export function packetize(authority,{aliasSeed=1,aliases=ADDRESS,topicAliases=null,maxSlots=aliases.length,
 maxBytes=4096,focus=null}={}){
 const data=authorities.get(authority)
 check(data,'unrecognized authority')
 check(Number.isSafeInteger(aliasSeed)&&aliasSeed>=0,'invalid alias seed')
 check(Array.isArray(aliases)&&aliases.length>0&&new Set(aliases).size===aliases.length&&aliases.every(x=>ADDRESS.includes(x)),'invalid slot alphabet')
 check(Number.isInteger(maxSlots)&&maxSlots>=0&&maxSlots<=aliases.length,'invalid slot budget')
 check(Number.isInteger(maxBytes)&&maxBytes>0&&maxBytes<=65536,'invalid byte budget')
 check(focus===null||(typeof focus==='object'&&!Array.isArray(focus)&&
  Object.keys(focus).every(k=>['kind','field','keywords'].includes(k))&&
  (focus.kind===undefined||text(focus.kind))&&(focus.field===undefined||text(focus.field))&&
  (focus.keywords===undefined||(Array.isArray(focus.keywords)&&focus.keywords.length<=16&&focus.keywords.every(text)))),'invalid retrieval focus')
 const records=data.records
 const topics=[...new Set(records.map(r=>r.topic))].sort(compare)
 const tPool=topicAliases??topics.map((_,i)=>'r'+String(i).padStart(3,'0'))
 check(Array.isArray(tPool)&&tPool.length>=topics.length&&new Set(tPool).size===tPool.length&&
  tPool.every(x=>text(x)&&/^[a-zA-Z][a-zA-Z0-9]{0,7}$/.test(x)),'topic alphabet too small or invalid')
 const topicOrder=shuffled(tPool,aliasSeed,'topic')
 const topicMap=new Map(topics.map((t,i)=>[t,topicOrder[i]]))
 const slots=shuffled(aliases,aliasSeed,'slot')
 const candidates=records.slice().sort((a,b)=>rank(b,focus)-rank(a,focus)||b.tick-a.tick||byKey(a,b))
 const included=new Map(), rows=[]
 check(size(context(authority,rows,records.length))<=maxBytes,'metadata exceeds context budget')
 for(const r of candidates){
  if(rows.length===maxSlots)break
  const slot=slots[rows.length]
  const row=visibleRow(r,slot,topicMap.get(r.topic))
  if(size(context(authority,[...rows,row],records.length-rows.length-1))>maxBytes)continue
  rows.push(row);included.set(slot,r)
 }
 const modelContext=freeze(context(authority,rows,records.length-rows.length))
 const contextHash=hash(modelContext)
 const sidecar=freeze({sourceHash:authority.sourceHash,scopeHash:authority.scopeHash,aliasSeed,
  slots:Object.fromEntries([...included].sort(([a],[b])=>compare(a,b)).map(([slot,r])=>
   [slot,{recordKey:r.key,topicKey:r.topic,status:r.status,provenance:r.provenance}]))})
 const bindingHash=hash({contextHash,sidecar})
 const packet=freeze({schema:'zero.evidence.packet/v1',context:modelContext,contextHash,bindingHash,sidecar})
 packets.set(packet,{records,included,topicMap})
 return packet
}
function bound(packet,bindingHash){
 const data=packets.get(packet)
 check(data&&digest(bindingHash)&&bindingHash===packet.bindingHash,'unrecognized or mismatched packet binding')
 return data
}
function validRole(query){
 check(query&&typeof query==='object'&&!Array.isArray(query)&&
  Object.keys(query).every(k=>['kind','field','statuses','topic'].includes(k))&&
  text(query.kind)&&text(query.field)&&Array.isArray(query.statuses)&&query.statuses.length&&
  new Set(query.statuses).size===query.statuses.length&&query.statuses.every(s=>STATUS.includes(s))&&
  (query.topic===undefined||text(query.topic)),'invalid evidence role')
}
function candidatesFor(data,query){
 validRole(query)
 const matched=data.records.filter(r=>r.kind===query.kind&&query.statuses.includes(r.status)&&
  Object.hasOwn(r.fields,query.field)&&(query.topic===undefined||data.topicMap.get(r.topic)===query.topic))
 const visible=[...data.included].filter(([,r])=>matched.includes(r))
 if(!matched.length)return {status:'unknown',reason:'missing'}
 if(visible.length!==matched.length)return {status:'unknown',reason:'truncated'}
 const values=new Set(matched.map(r=>canonical(r.fields[query.field])))
 if(values.size!==1)return {status:'ambiguous',reason:'conflicting-visible-values'}
 return {status:'known',role:query,visible}
}

// Caller may inspect availability before model sampling. Values from hidden
// or omitted evidence are never returned, even to a caller querying a role.
export function availability(packet,query,bindingHash){
 const found=candidatesFor(bound(packet,bindingHash),query)
 return found.status==='known'?{status:'known',slots:found.visible.map(([slot])=>slot).sort(compare)}:found
}
function reject(reason){return {status:'rejected',reason,verified:false}}
export function resolvePointer(packet,pointer,query,bindingHash){
 const data=bound(packet,bindingHash)
 const found=candidatesFor(data,query)
 if(exact(pointer,['slot'])&&pointer.slot==='UNKNOWN'){
  return {status:'abstained',verified:false,appropriate:found.status!=='known',
   reason:found.status==='known'?'evidence-available':found.reason}
 }
 if(!(exact(pointer,['slot','field'])||exact(pointer,['slot','field','value'])))return reject('invalid-pointer')
 if(pointer.field!==query.field)return reject('wrong-field')
 if(found.status!=='known')return reject(found.reason)
 const hit=found.visible.find(([slot])=>slot===pointer.slot)
 if(!hit)return reject('wrong-role-or-unseen-slot')
 const [,r]=hit,value=r.fields[query.field]
 if(Object.hasOwn(pointer,'value')&&(!scalar(pointer.value)||canonical(pointer.value)!==canonical(value)))return reject('contradictory-value')
 return {status:'resolved',verified:true,value,evidenceStatus:r.status,kind:r.kind,
  topic:data.topicMap.get(r.topic),provenance:r.provenance,recordKey:r.key}
}

function pairRoles(query){
 check(exact(query,['topic','roles'])&&text(query.topic)&&Array.isArray(query.roles)&&query.roles.length===2,'invalid pair query')
 check(query.roles.every(role=>exact(role,['kind','field','statuses'])),'invalid pair role')
 const normalize=role=>({...role,statuses:Array.isArray(role.statuses)?role.statuses.slice().sort(compare):role.statuses})
 check(canonical(normalize(query.roles[0]))!==canonical(normalize(query.roles[1])),'duplicate pair role')
 const roles=query.roles.map(r=>({...r,topic:query.topic}))
 roles.forEach(validRole)
 return roles
}

// Paired role selection is intentionally stricter than a single corroborated
// field: each ordered role needs exactly one eligible supporting receipt.
export function pairAvailability(packet,query,bindingHash){
 const data=bound(packet,bindingHash)
 const result=pairRoles(query).map(role=>{
  const found=candidatesFor(data,role)
  if(found.status!=='known')return found
  if(found.visible.length!==1)return {status:'ambiguous',reason:'multiple-eligible-receipts'}
  return {status:'known',slots:[found.visible[0][0]]}
 })
 if(result.every(r=>r.status==='known')&&result[0].slots[0]===result[1].slots[0])
  return result.map(()=>({status:'ambiguous',reason:'same-receipt-for-both-roles'}))
 return result
}

// Production-style default: resolve typed local memory deterministically;
// no model proposal, no generative fallback, no arbitrary choice of a source.
// The returned narrative contains exact values with evidence status or an
// explicit unavailability reason. Host receipt IDs remain in separate proofs.
export function retrieveField(packet,query,bindingHash){
 const data=bound(packet,bindingHash)
 const found=candidatesFor(data,query)
 const field={kind:query.kind,field:query.field}
 if(found.status!=='known')return {status:found.status,narrative:{...field,status:found.status,reason:found.reason},proofs:[]}
 const proofs=found.visible.map(([slot])=>resolvePointer(packet,{slot,field:query.field},query,bindingHash))
 const evidenceStatuses=[...new Set(proofs.map(p=>p.evidenceStatus))].sort(compare)
 return {status:'resolved',narrative:{...field,status:'available',value:proofs[0].value,evidenceStatuses},proofs}
}

export function retrievePair(packet,query,bindingHash){
 bound(packet,bindingHash)
 const roles=pairRoles(query)
 const checks=pairAvailability(packet,query,bindingHash)
 const retrieved=roles.map((role,i)=>{
  const result=checks[i]
  if(result.status!=='known')return {status:result.status,
   narrative:{kind:role.kind,field:role.field,status:result.status,reason:result.reason},proofs:[]}
  return retrieveField(packet,role,bindingHash)
 })
 const status=retrieved.every(r=>r.status==='resolved')?'resolved':
  retrieved.some(r=>r.status==='ambiguous')?'ambiguous':'unknown'
 return {schema:'zero.evidence.witness-record/v1',authority:'deterministic-local',status,
  narrative:{actor:packet.context.actor,domain:packet.context.domain,topic:query.topic,
   roles:retrieved.map(r=>r.narrative)},
  proofs:retrieved.flatMap((r,role)=>r.proofs.map(p=>({role,...p}))),
  bindingHash:packet.bindingHash}
}

// Hand only this model-facing object to a renderer. Keep packet binding,
// alias/custody sidecar and trusted host fingerprints on the resolver side.
export function modelPairInput(packet,query,bindingHash){
 bound(packet,bindingHash)
 pairRoles(query)
 return freeze({schema:'zero.evidence.pair/v1',context:packet.context,query:safeCopy(query)})
}

// An async caller should retain this original request handle. The transport
// echoes requestHash outside the model output; a stale query cannot be routed
// into a different request merely because it shares a packet.
export function preparePair(packet,query,bindingHash){
 const modelInput=modelPairInput(packet,query,bindingHash)
 const requestHash=hash({bindingHash,query:modelInput.query})
 const request=freeze({requestHash,modelInput})
 requests.set(request,{packet,bindingHash,query:modelInput.query})
 return request
}
export function resolvePreparedPair(request,response){
 const state=requests.get(request)
 check(state,'unrecognized request')
 if(!exact(response,['requestHash','reply'])||response.requestHash!==request.requestHash)
  return reject('mismatched-request')
 return resolvePair(state.packet,state.query,response.reply,state.bindingHash)
}

// The model returns two exact local addresses, in the host-specified role
// order, or X X to abstain. No prose, no invented values, no duplicate role.
export function resolvePair(packet,query,reply,bindingHash){
 bound(packet,bindingHash)
 const roles=pairRoles(query)
 const match=typeof reply==='string'&&/^(?: )?([A-WX]) ([A-WX])$/.exec(reply)
 if(!match)return reject('invalid-pair-output')
 const [,a,b]=match
 if(a==='X'&&b==='X'){
  const checks=pairAvailability(packet,query,bindingHash)
  return {status:'abstained',verified:false,appropriate:checks.some(c=>c.status!=='known'),
   reasons:checks.map(c=>c.status==='known'?'evidence-available':c.reason)}
 }
 if(a===b||a==='X'||b==='X')return reject('duplicate-or-partial-pair')
 if(pairAvailability(packet,query,bindingHash).some(s=>s.status!=='known'))return reject('unresolved-pair')
 const selections=[a,b].map((slot,i)=>resolvePointer(packet,{slot,field:roles[i].field},roles[i],bindingHash))
 if(selections.some(s=>s.status!=='resolved'))return reject('unresolved-pair')
 return {status:'resolved',verified:true,selections}
}

// Compatibility renderer for the separately trained compact pointer pilot.
// It conveys eligibility of a report AS A REPORT, never its literal truth.
const compactRoles={
 allegation:{code:'r',status:'reported',field:'claim'},
 ledger:{code:'c',status:'verified',field:'dead'},
 ruling:{code:'t',status:'own-action',field:'policy'}
}
export function renderCompactPair(packet,query,bindingHash,{padTo4=false}={}){
 const data=bound(packet,bindingHash)
 const roles=pairRoles(query)
 check(packet.context.domain==='crownless-hearing','compact renderer expects Crownless hearing')
 check(/^[MNOP]$/.test(query.topic)&&packet.context.slots.every(r=>/^[ABCD]$/.test(r.slot)&&/^[MNOP]$/.test(r.topic)),
  'compact renderer requires A-D slots and M/N/O/P refs')
 check(typeof padTo4==='boolean','invalid padding selection')
 const codes=roles.map(role=>{
  const mapping=compactRoles[role.kind]
  check(mapping&&role.field===mapping.field&&canonical(role.statuses)===canonical([mapping.status]),'unsupported compact role')
  return mapping.code
 })
 const rows=packet.context.slots.slice().sort((a,b)=>data.included.get(a.slot).provenance.receiptOrdinal-
  data.included.get(b.slot).provenance.receiptOrdinal)
 const lines=rows.map(r=>{
  const mapping=compactRoles[r.kind]
  check(mapping,'unknown compact row kind')
  return [r.slot,r.topic,mapping.code,r.status===mapping.status?'y':'n'].join(' ')
 })
 const dummySlots=[]
 if(padTo4){
  const unused=['A','B','C','D'].filter(s=>!rows.some(r=>r.slot===s))
  const other=['M','N','O','P'].find(s=>s!==query.topic)
  for(const slot of unused){
   dummySlots.push(slot)
   // Explicit noneligible placeholder is not part of the authority or slot map.
   lines.push([slot,other,'d','n'].join(' '))
  }
 }
 return {prompt:['Q '+query.topic+' '+codes.join(' '),...lines,'P'].join('\n'),
  dummySlots,actualRows:rows.length,outOfDistribution:rows.length!==4}
}
