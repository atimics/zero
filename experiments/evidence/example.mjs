// Local deterministic integration demonstration; does not call a model.
import fs from 'node:fs'
import {createHash} from 'node:crypto'
import {gunzipSync} from 'node:zlib'
import {hash} from '../causality/events.mjs'
import {crownlessAuthority,literaryAuthority,packetize,modelPairInput,
 pairAvailability,renderCompactPair,resolvePair} from './resolver.mjs'

const sha=bytes=>createHash('sha256').update(bytes).digest('hex')
function pinned(path,expected){
 const bytes=fs.readFileSync(path)
 if(sha(bytes)!==expected)throw new TypeError('pinned source mismatch: '+path)
 return bytes
}
// Trust comes from the exact prior experimental artifacts, not model output.
// A production host must supply its own authenticated canonical receipts.
const actorFixture=pinned('experiments/causality/fixtures/crownless-observations.json',
 '9762f2d3f1c09b6d920c803adfe762d3a66ccc55bcd6206c9402ca9afafb5ad1')
const firstReceipt=pinned('experiments/causality/first-receipt.json.gz',
 '43a6f14e13b987391799475740d02655ab1fc562b8f904bbde7dde0c825b8cae')
const actors=JSON.parse(actorFixture)
const worlds=JSON.parse(gunzipSync(firstReceipt))
const crownless=actors.map(actor=>{
 const authority=crownlessAuthority(actor,{trustedActorPacketHash:hash(actor)})
 const packet=packetize(authority,{aliasSeed:7,aliases:['A','B','C','D'],topicAliases:['M','N','O','P'],maxBytes:1024})
 const query={topic:packet.context.slots.find(x=>x.kind==='allegation').topic,
  roles:[{kind:'allegation',field:'claim',statuses:['reported']},{kind:'ledger',field:'dead',statuses:['verified']}]}
 const known=pairAvailability(packet,query,packet.bindingHash)
 const oracleReply=known.every(r=>r.status==='known')?' '+known.map(r=>r.slots[0]).join(' '):' X X'
 return {branch:actor.branch,modelInput:modelPairInput(packet,query,packet.bindingHash),
  compact:renderCompactPair(packet,query,packet.bindingHash,{padTo4:true}),
  selectionSource:'host-oracle-example-not-model',oracleReply,
  result:resolvePair(packet,query,oracleReply,packet.bindingHash),bindingHash:packet.bindingHash,sidecar:packet.sidecar}
})
const literary=worlds.schedules.map(run=>{
 const work=run.works.find(w=>w.author==='Mera Rillbank')
 const authority=literaryAuthority(run,work.id,{trustedArchiveHash:run.archiveHash,
  trustedTraceHash:run.traceHash,trustedOrderHash:hash(run.order)})
 const packet=packetize(authority,{aliasSeed:55,maxBytes:16384,focus:{kind:'notice',field:'object',keywords:['roost chimney','old seal']}})
 return {schedule:run.label,contextHash:packet.contextHash,bindingHash:packet.bindingHash,
  included:packet.context.slots.length,omitted:packet.context.omitted,
  selectedReports:packet.context.slots.filter(x=>x.status==='reported'&&
   ['the roost chimney','the old seal'].includes(x.fields.object)).map(x=>({...x,
    provenance:packet.sidecar.slots[x.slot].provenance}))}
})
console.log(JSON.stringify({schema:'zero.evidence.example/v1',
 interpretation:'Typed local records; oracle selection only, no neural inference or game mutation.',
 crownless,literary},null,2))
