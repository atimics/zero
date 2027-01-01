import assert from 'node:assert/strict'
import test from 'node:test'
import fs from 'node:fs'
import {adaptActorObservation} from '../causality/crownless_adapter.mjs'

// Synthetic schema-conformance fixture, not a real player event or imported corpus.
const actor=(before)=>({schema:'crownless.causal.observation.v1',sourceSchema:'crownless.causal.hearing.v1',
 campaign:'illustrative-campaign',branch:before?'before-SECRET':'after-SECRET',generationKey:'seed17:feast123:Iona',
 actor:'Iona',phase:'seal-hearing',tick:10,observations:[
  {id:'claim-RECEIPT',tick:8,kind:'claim-received',source:'ember',witness:'Iona',claim:'theft',verified:false},
  ...(before?[{id:'ledger-RECEIPT',tick:9,kind:'ledger-received',source:'archive',witness:'Iona',verified:true,
   record:{sourceId:'CAMPAIGN-INCIDENT-SECRET',act:3,lair:0,dead:2,rule:1}}]:[]),
  {id:'ruling-RECEIPT',tick:10,kind:'ruling',source:'self',witness:'Iona',policy:before?'admit':'embargo'}]})

test('actor observations serialize only received evidence; branch IDs never enter input/seed',()=>{
 const before=adaptActorObservation(actor(true)),after=adaptActorObservation(actor(false))
 assert.equal(before.samplingSeed,after.samplingSeed)
 assert.ok(before.modelInput.notes.some(n=>n.kind==='received-ledger'&&n.dead===2))
 assert.ok(!after.modelInput.notes.some(n=>n.kind==='received-ledger'))
 for(const x of [before,after]){
  assert.ok(x.modelInput.notes.some(n=>n.kind==='reported-allegation'&&!n.verified))
  assert.doesNotMatch(x.prompt,/SECRET|RECEIPT|illustrative-campaign|seed17/)
  assert.doesNotMatch(JSON.stringify(x.modelInput),/branch|campaign|receiptId|SECRET|RECEIPT/)
 }
 assert.notEqual(before.inputHash,after.inputHash)
 assert.equal(after.prompt.includes('dead'),false)
})

test('changing only campaign/branch/receipt identity cannot change prompt or shared draw',()=>{
 const x=actor(true),a=adaptActorObservation(x)
 x.campaign='another-campaign';x.branch='another-branch'
 x.observations.forEach((r,i)=>r.id='new:'+i)
 x.observations[1].record.sourceId='different-origin-metadata'
 const b=adaptActorObservation(x)
 assert.equal(a.inputHash,b.inputHash);assert.equal(a.prompt,b.prompt)
 assert.equal(a.samplingSeed,b.samplingSeed);assert.notEqual(a.provenance.actorPacketHash,b.provenance.actorPacketHash)
})

test('reject full journal, unknown fields, sibling/future deliveries or claim presented as truth',()=>{
 const source=actor(true)
 assert.throws(()=>adaptActorObservation({...source,schema:'crownless.causal.hearing.v1'}))
 assert.throws(()=>adaptActorObservation({...source,journal:[]}))
 assert.throws(()=>adaptActorObservation({...source,sibling:actor(false)}))
 for(const mutate of [
  a=>a.observations[0].verified=true,
  a=>a.observations[1].tick=11,
  a=>a.observations[1].witness='Mara',
  a=>a.observations[1].id=a.observations[0].id,
  a=>a.observations[1].record.truth=true,
  a=>a.observations[2].policy='embargo',
  a=>a.observations[1].record.dead=0
 ]){
  const a=structuredClone(source);mutate(a);assert.throws(()=>adaptActorObservation(a))
 }
})

test('exact exported Crownless replay fixture conforms and preserves branch isolation',()=>{
 const fixture=JSON.parse(fs.readFileSync('experiments/causality/fixtures/crownless-observations.json'))
 const [before,after]=fixture.map(adaptActorObservation)
 assert.equal(before.samplingSeed,after.samplingSeed)
 assert.ok(before.modelInput.notes.some(n=>n.kind==='received-ledger'&&n.dead===6&&n.lair===0&&n.rule===1))
 assert.ok(!after.modelInput.notes.some(n=>n.kind==='received-ledger'))
 assert.ok(before.modelInput.notes.some(n=>n.kind==='own-ruling'&&n.policy==='admit'))
 assert.ok(after.modelInput.notes.some(n=>n.kind==='own-ruling'&&n.policy==='embargo'))
 for(const x of [before,after])assert.doesNotMatch(x.prompt,/fixture-campaign|receive-seal|seal-receive|17:dragon/)
})

test('stored frozen 5M first raw panel is bound to the exact exported actor packets',()=>{
 const fixture=JSON.parse(fs.readFileSync('experiments/causality/fixtures/crownless-observations.json'))
 const rows=fs.readFileSync('experiments/causality/hearing-first.jsonl','utf8').trim().split('\n').map(JSON.parse)
 assert.equal(rows.length,2)
 for(const [i,a] of fixture.map(adaptActorObservation).entries()){
  const r=rows[i]
  assert.equal(r.schema,'zero.crownless-neural/v1')
  assert.equal(r.inputHash,a.inputHash)
  assert.equal(r.prompt,a.prompt)
  assert.equal(r.samplingSeed,a.samplingSeed) // decimal string avoids JS rounding
  assert.deepEqual(r.provenance,a.provenance)
  assert.equal(r.modelStep,11800)
  assert.equal(r.parameters,5049600)
  assert.equal(r.generationTokenIds.length,128)
  assert.ok(r.generationTokenIds.every(x=>Number.isInteger(x)&&x>=0&&x<2048))
 }
 assert.equal(rows[0].samplingSeed,rows[1].samplingSeed)
 assert.notDeepEqual(rows[0].promptTokenIds,rows[1].promptTokenIds)
 assert.notDeepEqual(rows[0].generationTokenIds,rows[1].generationTokenIds)
})
