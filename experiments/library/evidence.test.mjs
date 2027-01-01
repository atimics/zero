import assert from 'node:assert/strict'
import test from 'node:test'
import fs from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {hash,canonical} from '../causality/events.mjs'
import {crownlessAuthority,literaryAuthority,packetize,availability,resolvePointer,resolvePair,modelPairInput,pairAvailability,renderCompactPair,preparePair,resolvePreparedPair,retrieveField,retrievePair} from '../evidence/resolver.mjs'

import {retrieveHearing} from '../evidence/retrieve.mjs'

const actors=JSON.parse(fs.readFileSync('experiments/causality/fixtures/crownless-observations.json'))
const pair=JSON.parse(gunzipSync(fs.readFileSync('experiments/causality/first-receipt.json.gz')))
const compact={aliasSeed:7,aliases:['A','B','C','D'],topicAliases:['m','n','p','q'],maxBytes:1024}
const actorHashes=actors.map(hash) // trusted pinned exporter fixture in this test
const actorAuthority=i=>crownlessAuthority(actors[i],{trustedActorPacketHash:actorHashes[i]})
const actorPacket=i=>packetize(actorAuthority(i),compact)
const allegation={kind:'allegation',field:'claim',statuses:['reported']}
const count={kind:'ledger',field:'dead',statuses:['verified']}
const findTopic=p=>p.context.slots.find(s=>s.kind==='allegation').topic
const query=p=>({topic:findTopic(p),roles:[allegation,count]})
const withTopic=(p,r)=>({...r,topic:findTopic(p)})
const hit=(p,r)=>availability(p,withTopic(p,r),p.bindingHash).slots?.[0]
const pairReply=p=>' '+hit(p,allegation)+' '+hit(p,count)

test('exact Crownless fixture supports ordered two-role resolution or explicit missing-evidence abstain',()=>{
 const before=actorPacket(0),after=actorPacket(1)
 const found=resolvePair(before,query(before),pairReply(before),before.bindingHash)
 assert.equal(found.verified,true)
 assert.deepEqual(found.selections.map(s=>[s.value,s.evidenceStatus]),[['theft','reported'],[6,'verified']])
 const model=modelPairInput(before,query(before),before.bindingHash)
 assert.deepEqual(Object.keys(model).sort(),['context','query','schema'])
 assert.doesNotMatch(JSON.stringify(model),/bindingHash|sidecar|receiptIds|fixture-campaign|sourceId|generationKey/)
 assert.throws(()=>modelPairInput(before,{topic:findTopic(before),roles:[allegation,allegation]},before.bindingHash),/duplicate pair role/)
 assert.equal(found.selections[1].provenance.sourceId,actors[0].observations[1].record.sourceId)
 const unknown=resolvePair(after,query(after),' X X',after.bindingHash)
 assert.equal(unknown.verified,false)
 assert.equal(unknown.appropriate,true)
 assert.deepEqual(unknown.reasons,['evidence-available','missing'])
 assert.equal(availability(after,withTopic(after,count),after.bindingHash).status,'unknown')
 assert.equal(resolvePair(before,query(before),' X X',before.bindingHash).appropriate,false)
 assert.doesNotMatch(JSON.stringify(after.context),/ledger|dead|6/)
})

test('aliases are neutral, deterministic, seed-permuted, and omit all stable host IDs',()=>{
 const a=actorPacket(0),b=actorPacket(0)
 assert.deepEqual(a,b)
 const variants=new Set([1,2,3,4,5,6,7,8,9].map(aliasSeed=>canonical(packetize(actorAuthority(0),{...compact,aliasSeed}).context.slots)))
 assert.ok(variants.size>1)
 const changed=structuredClone(actors[0])
 changed.campaign='different-campaign';changed.branch='different-branch'
 changed.observations.forEach((o,i)=>o.id='different-receipt:'+i)
 changed.observations[1].record.sourceId='different-source'
 const c=packetize(crownlessAuthority(changed,{trustedActorPacketHash:hash(changed)}),compact)
 assert.deepEqual(a.context,c.context)
 assert.equal(a.contextHash,c.contextHash)
 assert.notEqual(a.bindingHash,c.bindingHash)
 for(const x of [a,c])assert.doesNotMatch(JSON.stringify(x.context),/fixture-campaign|receive-seal|generationKey|receiptId|different-|17:dragon/)
})

test('hallucinated or wrong-type values, invalid pointers, reversed roles, and conflicting role status rejected',()=>{
 const p=actorPacket(0),q=withTopic(p,count),slot=hit(p,count)
 assert.equal(resolvePointer(p,{slot,field:'dead',value:6},q,p.bindingHash).verified,true)
 for(const pointer of [{slot,field:'dead',value:7},{slot,field:'dead',value:'6'},
  {slot,field:'policy'},{slot:'Z99',field:'dead'},{slot,field:'dead',prose:'invented'},
  {slot:hit(p,allegation),field:'dead'}])assert.equal(resolvePointer(p,pointer,q,p.bindingHash).status,'rejected')
 assert.equal(resolvePointer(p,{slot:hit(p,allegation),field:'claim'},
  {...withTopic(p,allegation),statuses:['verified']},p.bindingHash).status,'rejected')
 assert.equal(resolvePair(p,query(p),' '+hit(p,count)+' '+hit(p,allegation),p.bindingHash).status,'rejected')
 for(const reply of [' A A',' X A','X X invented','I think the ledger says 7',' A Z'])
  assert.equal(resolvePair(p,query(p),reply,p.bindingHash).status,'rejected')
})

test('authority must bind the unchanged trusted host packet; model cannot replace sidecar or reuse sibling binding',()=>{
 const p=actorPacket(0),other=actorPacket(1)
 const tampered=structuredClone(actors[0]);tampered.observations[1].record.dead=99
 assert.throws(()=>crownlessAuthority(tampered,{trustedActorPacketHash:actorHashes[0]}),/authority mismatch/)
 assert.throws(()=>crownlessAuthority(actors[0]),/authority mismatch/)
 const dup=structuredClone(actors[0]);dup.observations[1].id=dup.observations[0].id
 assert.throws(()=>crownlessAuthority(dup,{trustedActorPacketHash:hash(dup)}),/duplicate/)
 const wrong=structuredClone(actors[0]);wrong.observations[1].witness='Mara'
 assert.throws(()=>crownlessAuthority(wrong,{trustedActorPacketHash:hash(wrong)}))
 assert.throws(()=>packetize({...actorAuthority(0)},compact),/unrecognized authority/)
 assert.throws(()=>resolvePair(other,query(other),pairReply(p),p.bindingHash),/mismatched packet binding/)
 assert.equal(resolvePair(other,query(other),pairReply(p),other.bindingHash).status,'rejected')
 assert.throws(()=>resolvePointer(structuredClone(p),{slot:'UNKNOWN'},withTopic(p,count),p.bindingHash),/unrecognized/)
 assert.throws(()=>{p.sidecar.slots[hit(p,count)].provenance.receiptIds[0]='forged'})
})

test('byte and slot budgets are deterministic, omit whole records and never claim absent evidence is false',()=>{
 const p=packetize(actorAuthority(0),{...compact,maxSlots:0})
 assert.equal(p.context.omitted,3);assert.equal(p.context.slots.length,0)
 const q={kind:'ledger',field:'dead',statuses:['verified']}
 assert.deepEqual(availability(p,q,p.bindingHash),{status:'unknown',reason:'truncated'})
 assert.deepEqual(resolvePointer(p,{slot:'UNKNOWN'},q,p.bindingHash),
  {status:'abstained',verified:false,appropriate:true,reason:'truncated'})
 const tight=packetize(actorAuthority(0),{...compact,maxBytes:200,focus:{kind:'ledger',field:'dead'}})
 assert.ok(Buffer.byteLength(canonical(tight.context),'utf8')<=200)
 assert.ok(tight.context.omitted>0)
 assert.throws(()=>packetize(actorAuthority(0),{...compact,maxBytes:1}),/metadata exceeds/)
})

const runAuthority=(run,author='Mera Rillbank')=>literaryAuthority(run,run.works.find(w=>w.author===author).id,
 {trustedArchiveHash:run.archiveHash,trustedTraceHash:run.traceHash,trustedOrderHash:hash(run.order)})
const literatureOptions={aliasSeed:55,maxBytes:16384,focus:{kind:'notice',field:'subject',keywords:['stranded children']}}
test('literary memory resolver follows actual earlier deliveries, keeps received claims as reports',()=>{
 const [a,b,c]=pair.schedules
 const aa=packetize(runAuthority(a),literatureOptions),bb=packetize(runAuthority(b),literatureOptions)
 const cc=packetize(runAuthority(c),literatureOptions)
 assert.deepEqual(aa.context,cc.context)
 assert.notEqual(aa.bindingHash,bb.bindingHash)
 // The bounded generic prompt can legitimately clip the changed claim. A
 // topic-focused retrieval must recover the changed local document report.
 const focused={...literatureOptions,focus:{kind:'notice',field:'object',keywords:['roost chimney','old seal']}}
 const ax=packetize(runAuthority(a),focused),bx=packetize(runAuthority(b),focused)
 assert.notEqual(ax.contextHash,bx.contextHash)
 const work=a.works.find(w=>w.author==='Mera Rillbank')
 const allowed=new Set(work.observation.received.map(x=>x.deliveryId))
 for(const [slot,side] of Object.entries(aa.sidecar.slots)){
  const r=aa.context.slots.find(x=>x.slot===slot)
  assert.ok(r)
  if(side.provenance.documentId){
   assert.ok(allowed.has(side.provenance.receiptIds[0]))
   assert.ok(['reported','custody'].includes(r.status))
  }
  assert.ok(!('truth'in r.fields)&&!('witness'in r.fields))
 }
 assert.doesNotMatch(JSON.stringify(aa.context),/truth|receiptIds|eventId|deliveryId|bindingHash/)
})

test('competing reports stay distinct and an ambiguous role cannot become a certified value',()=>{
 const p=packetize(runAuthority(pair.schedules[0]),{...literatureOptions,focus:{kind:'notice',field:'subject',keywords:['stranded children']}})
 const claims=p.context.slots.filter(r=>r.kind==='notice'&&r.fields.object==='the stranded children'&&r.status==='reported')
 const groups=new Map()
 for(const row of claims){const arr=groups.get(row.topic)??[];arr.push(row);groups.set(row.topic,arr)}
 const rival=[...groups.values()].find(rs=>new Set(rs.map(r=>r.fields.subject)).size>1)
 assert.ok(rival?.length>=2)
 const q={topic:rival[0].topic,kind:'notice',field:'subject',statuses:['reported']}
 const result=availability(p,q,p.bindingHash)
 assert.equal(result.status,'ambiguous')
 assert.equal(resolvePointer(p,{slot:rival[0].slot,field:'subject'},q,p.bindingHash).status,'rejected')
 assert.equal(resolvePointer(p,{slot:'UNKNOWN'},q,p.bindingHash).appropriate,true)
})

test('tampered literary source or forged custody/sibling text cannot overwrite original observations',()=>{
 const [a,b]=pair.schedules
 const edited=structuredClone(a)
 const w=edited.works.find(x=>x.author==='Mera Rillbank')
 w.observation.received[0].text='invented sibling content'
 assert.throws(()=>literaryAuthority(edited,w.id,{trustedArchiveHash:a.archiveHash,trustedTraceHash:a.traceHash,trustedOrderHash:hash(a.order)}),/authority mismatch/)
 const edited2=structuredClone(b)
 const w2=edited2.works.find(x=>x.author==='Mera Rillbank')
 const ix=w2.observation.received.findIndex(x=>x.author==='Alma Peverell')
 w2.observation.received[ix]=structuredClone(a.works.find(x=>x.author==='Mera Rillbank').observation.received.find(x=>x.author==='Alma Peverell'))
 w2.observationHash=hash(w2.observation);edited2.archiveHash=hash(edited2.works)
 assert.throws(()=>literaryAuthority(edited2,w2.id,{trustedArchiveHash:edited2.archiveHash,trustedTraceHash:b.traceHash,trustedOrderHash:hash(b.order)}),/publication receipt mismatch/)
 const duplicate=structuredClone(a)
 duplicate.receipts.push(duplicate.receipts[0])
 duplicate.traceHash=hash(duplicate.receipts.slice().sort((x,y)=>x.eventId<y.eventId?-1:x.eventId>y.eventId?1:0))
 assert.throws(()=>literaryAuthority(duplicate,w.id,{trustedArchiveHash:a.archiveHash,trustedTraceHash:duplicate.traceHash,trustedOrderHash:hash(a.order)}),/duplicate event|receipt order/)
})

test('trusted schedule binds receipt order even when canonical sorted trace hash is unchanged',()=>{
 const run=pair.schedules[0],m=run.works.find(x=>x.author==='Mera Rillbank')
 const changed=structuredClone(run)
 const indices=changed.receipts.flatMap((r,i)=>r.kind==='deliver'&&r.recipient===m.id&&r.copy?[i]:[])
 assert.ok(indices.length>=2)
 const [i,j]=indices
 ;[changed.receipts[i],changed.receipts[j]]=[changed.receipts[j],changed.receipts[i]]
 const opts={trustedArchiveHash:run.archiveHash,trustedTraceHash:run.traceHash,trustedOrderHash:hash(run.order)}
 assert.throws(()=>literaryAuthority(changed,m.id,opts),/receipt order/)
 ;[changed.order[i],changed.order[j]]=[changed.order[j],changed.order[i]]
 assert.throws(()=>literaryAuthority(changed,m.id,opts),/ordered schedule/)
})

test('compact pilot renderer aligns uppercase refs, chronological actual receipt rows and noneligible dummies',()=>{
 const p=packetize(actorAuthority(0),{...compact,topicAliases:['M','N','O','P']})
 const q=query(p)
 const raw=renderCompactPair(p,q,p.bindingHash)
 const lines=raw.prompt.split('\n')
 assert.match(lines[0],/^Q [MNOP] r c$/)
 assert.match(lines[1],/^[ABCD] [MNOP] r y$/)
 assert.match(lines[2],/^[ABCD] [MNOP] c y$/)
 assert.match(lines[3],/^[ABCD] [MNOP] t y$/)
 assert.equal(lines[4],'P')
 assert.equal(raw.outOfDistribution,true)
 const pad=renderCompactPair(p,q,p.bindingHash,{padTo4:true})
 assert.equal(pad.dummySlots.length,1)
 assert.match(pad.prompt.split('\n')[4],/^[ABCD] [MNOP] d n$/)
 assert.ok(!p.context.slots.some(r=>r.slot===pad.dummySlots[0]))
 const forged=' '+hit(p,allegation)+' '+pad.dummySlots[0]
 assert.equal(resolvePair(p,q,forged,p.bindingHash).status,'rejected')
 assert.doesNotMatch(pad.prompt,/fixture-campaign|receive-seal|6|theft/)
})

test('paired roles require unique receipt even where multiple reports corroborate the same value',()=>{
 const p=packetize(runAuthority(pair.schedules[0]),literatureOptions)
 const g=new Map()
 for(const row of p.context.slots.filter(r=>r.kind==='notice'&&r.status==='reported')){
  const arr=g.get(row.topic)??[];arr.push(row);g.set(row.topic,arr)
 }
 const group=[...g.values()].find(rs=>rs.length>=2&&new Set(rs.map(r=>r.fields.object)).size===1)
 assert.ok(group?.length>=2)
 const q={topic:group[0].topic,roles:[{kind:'notice',field:'object',statuses:['reported']},
  {kind:'notice',field:'verb',statuses:['reported']}]}
 assert.equal(availability(p,{...q.roles[0],topic:q.topic},p.bindingHash).status,'known')
 assert.equal(pairAvailability(p,q,p.bindingHash)[0].status,'ambiguous')
 assert.equal(resolvePair(p,q,' '+group[0].slot+' '+group[1].slot,p.bindingHash).status,'rejected')
 assert.equal(resolvePair(p,q,' X X',p.bindingHash).appropriate,true)
})

test('two required roles cannot both borrow the same single receipt; stale requests are rejected',()=>{
 const p=actorPacket(0)
 const twoFields={topic:findTopic(p),roles:[count,{kind:'ledger',field:'rule',statuses:['verified']}]}
 assert.ok(pairAvailability(p,twoFields,p.bindingHash).every(r=>r.reason==='same-receipt-for-both-roles'))
 assert.equal(resolvePair(p,twoFields,' X X',p.bindingHash).appropriate,true)
 const request=preparePair(p,query(p),p.bindingHash)
 const other=preparePair(p,{topic:findTopic(p),roles:[allegation,{kind:'ruling',field:'policy',statuses:['own-action']}]},p.bindingHash)
 assert.notEqual(request.requestHash,other.requestHash)
 assert.equal(resolvePreparedPair(other,{requestHash:request.requestHash,reply:pairReply(p)}).status,'rejected')
 assert.equal(resolvePreparedPair(request,{requestHash:request.requestHash,reply:pairReply(p)}).verified,true)
 assert.throws(()=>resolvePreparedPair(structuredClone(request),{requestHash:request.requestHash,reply:pairReply(p)}),/unrecognized request/)
})

test('even internally inconsistent host fingerprints cannot omit a prior successful receipt from the shelf',()=>{
 const run=structuredClone(pair.schedules[0]),w=run.works.find(x=>x.author==='Mera Rillbank')
 w.observation.received.pop()
 w.observationHash=hash(w.observation)
 const pub=run.receipts.find(r=>r.kind==='publish'&&r.manuscriptId===w.id)
 pub.observedDeliveryIds=w.observation.received.map(x=>x.deliveryId)
 pub.observationHash=w.observationHash
 run.archiveHash=hash(run.works)
 run.traceHash=hash(run.receipts.slice().sort((x,y)=>x.eventId<y.eventId?-1:x.eventId>y.eventId?1:0))
 assert.throws(()=>literaryAuthority(run,w.id,{trustedArchiveHash:run.archiveHash,trustedTraceHash:run.traceHash,trustedOrderHash:hash(run.order)}),/missing or extra successful delivery/)
})

test('default host retrieval materializes exact partial witness records, independent of wrong model guesses',()=>{
 const before=retrieveHearing(actors[0],actorHashes[0])
 const after=retrieveHearing(actors[1],actorHashes[1])
 assert.equal(before.authority,'deterministic-local')
 assert.equal(before.status,'resolved')
 assert.deepEqual(before.narrative.roles.map(r=>[r.value,r.evidenceStatuses]),[['theft',['reported']],[6,['verified']]])
 assert.equal(after.status,'unknown')
 assert.equal(after.narrative.roles[0].value,'theft')
 assert.deepEqual(after.narrative.roles[1],{kind:'ledger',field:'dead',status:'unknown',reason:'missing'})
 assert.equal(after.proofs.length,1)
 for(const r of [before,after])assert.doesNotMatch(JSON.stringify(r.narrative),/fixture-campaign|receiptId|bindingHash|sourceId/)
 const p=actorPacket(0),q=query(p),fixed=retrievePair(p,q,p.bindingHash)
 assert.equal(resolvePair(p,q,' X X',p.bindingHash).appropriate,false)
 assert.equal(resolvePair(p,q,'invented deed',p.bindingHash).status,'rejected')
 assert.deepEqual(retrievePair(p,q,p.bindingHash),fixed)
 assert.throws(()=>retrieveHearing(actors[0],'0'.repeat(64)),/authority mismatch/)
})

test('single field host retrieval preserves corroboration, conflict and truncated facts without prose',()=>{
 const p=packetize(runAuthority(pair.schedules[0]),literatureOptions)
 const groups=new Map()
 for(const row of p.context.slots.filter(r=>r.kind==='notice'&&r.status==='reported')){
  const arr=groups.get(row.topic)??[];arr.push(row);groups.set(row.topic,arr)
 }
 const equal=[...groups.values()].find(rs=>rs.length>=2&&new Set(rs.map(r=>r.fields.object)).size===1)
 assert.ok(equal?.length>=2)
 const q={topic:equal[0].topic,kind:'notice',field:'object',statuses:['reported']}
 const known=retrieveField(p,q,p.bindingHash)
 assert.equal(known.status,'resolved')
 assert.ok(known.proofs.length>1)
 assert.deepEqual(known.narrative.evidenceStatuses,['reported'])
 const conflict=[...groups.values()].find(rs=>rs.length>=2&&new Set(rs.map(r=>r.fields.subject)).size>1)
 assert.ok(conflict?.length>=2)
 const ambiguous=retrieveField(p,{topic:conflict[0].topic,kind:'notice',field:'subject',statuses:['reported']},p.bindingHash)
 assert.equal(ambiguous.status,'ambiguous')
 assert.equal(ambiguous.proofs.length,0)
 assert.ok(!('value'in ambiguous.narrative))
 const tiny=packetize(actorAuthority(0),{...compact,maxSlots:0})
 const missing=retrieveField(tiny,count,tiny.bindingHash)
 assert.equal(missing.status,'unknown');assert.equal(missing.narrative.reason,'truncated')
})
