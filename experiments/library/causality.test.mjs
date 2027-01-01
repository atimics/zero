import assert from 'node:assert/strict'
import test from 'node:test'
import fs from 'node:fs'
import {data} from '../river/input.mjs'
import {hash,makeScenario,schedules,replay,runPaired,compare} from '../causality/events.mjs'

const {record:model}=JSON.parse(fs.readFileSync('docs/testimony.json'))
const make=seed=>runPaired(data,{seed,model})

test('same seed and legal schedule gives a byte-identical entire receipt',()=>{
 assert.deepEqual(make(1),make(1))
})
test('one adjacent conflict, no other reorder, and a disjoint permutation converges',()=>{
 const pair=make(1),[a,b,c]=pair.schedules
 const changed=a.order.flatMap((id,i)=>id!==b.order[i]?[i]:[])
 assert.equal(changed.length,2)
 assert.equal(changed[0]+1,changed[1])
 assert.equal(a.order[changed[0]],pair.conflict.deliveryId)
 assert.equal(b.order[changed[0]],pair.conflict.publishId)
 assert.deepEqual([...a.order].sort(),[...b.order].sort())
 const report=compare(pair)
 assert.ok(report.sourceCopyAvailable&&report.matchingCopy)
 assert.ok(report.beforeObserved&&!report.afterObserved)
 assert.ok(report.changedTexts.length>0)
 assert.ok(report.changedTexts.includes(pair.conflict.recipient))
 assert.ok(report.changedObservations.some(id=>id.endsWith('Mera Rillbank')))
 assert.equal(a.archiveHash,c.archiveHash)
 assert.equal(a.finalCustodyHash,c.finalCustodyHash)
 assert.equal(a.traceHash,c.traceHash)
 assert.deepEqual(a.works.filter(w=>w.year===20),b.works.filter(w=>w.year===20))
})
test('only prior receipt can reach a writer; no sibling, hidden truth, or future leakage',()=>{
 const result=make(1)
 for(const run of result.schedules){
  const written=new Map(), delivered=new Map()
  for(const receipt of run.receipts){
   if(receipt.kind==='publish'){
    const w=run.works.find(w=>w.id===receipt.manuscriptId)
    for(const item of w.observation.received){
     const r=delivered.get(item.deliveryId)
     assert.ok(r)
     assert.equal(r.recipient,w.id)
     assert.equal(r.copy.text,item.text)
     const source=written.get(item.id)
     assert.ok(source&&source.year<w.year)
     assert.equal(source.compositor.text,item.text)
     assert.ok(item.claims.every(c=>!('truth'in c)&&!('witness'in c)))
    }
    assert.ok(w.observation.notices.every(c=>!('truth'in c)))
    assert.ok(!('label'in w.observation)&&!('schedule'in w.observation))
    assert.equal(hash(w.observation),receipt.observationHash)
    written.set(w.id,w)
   }else if(receipt.copy)delivered.set(receipt.eventId,receipt)
  }
 }
 const [before,after]=result.schedules
 const m=after.works.find(w=>w.author==='Mera Rillbank')
 before.works.find(w=>w.author==='Mera Rillbank').observation.received[0].text='SIBLING_ONLY_SENTINEL'
 assert.doesNotMatch(JSON.stringify(m.observation),/SIBLING_ONLY_SENTINEL/)
})
test('illegal order and duplicate identities or recipient tampering are rejected',()=>{
 const s=makeScenario(data,1,model),order=schedules(s).before
 assert.throws(()=>replay(data,s,[...order.slice(1),order[1]]),/repeated schedule/)
 const early=[s.conflict.deliveryId,...order.filter(x=>x!==s.conflict.deliveryId)]
 assert.throws(()=>replay(data,s,early),/illegal schedule event/)
 const duplicate=structuredClone(s);duplicate.events.push(duplicate.events[0])
 assert.throws(()=>replay(data,duplicate,order),/scenario fingerprint mismatch/)
 const stale=structuredClone(s);stale.initialHash='0'.repeat(64)
 assert.throws(()=>replay(data,stale,order),/scenario fingerprint mismatch/)
 const wrong=structuredClone(s);wrong.events.find(e=>e.id===s.conflict.deliveryId).recipient=15
 assert.throws(()=>replay(data,wrong,order),/scenario fingerprint mismatch/)
})
test('unavailable copy is a recorded null delivery and no false branching claim',()=>{
 // Fixed seed panel: do not search on a literary result.
 for(const seed of [1000,1001,1002,1003,1004,1005,1006,1007]){
  const result=make(seed),summary=compare(result)
  assert.ok(summary.matchingCopy)
  assert.ok(summary.independentConverges)
  if(!summary.sourceCopyAvailable){
   assert.equal(summary.changedObservations.length,0)
   assert.equal(summary.changedTexts.length,0)
  }
 }
})
