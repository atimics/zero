// Opt-in adapter for the *actor* packet produced by Crownless's canonical
// hearing replay. Never ingest the analyst hearing/journal or mutate the game.
import {readFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {hash} from './events.mjs'

const HEARING='crownless.causal.hearing.v1'
const ACTOR='crownless.causal.observation.v1'
const OUTPUT='zero.crownless-account/v1'
const exact=(x,keys)=>x&&typeof x==='object'&&!Array.isArray(x)&&
 Object.keys(x).sort().join('|')===keys.slice().sort().join('|')
const string=x=>typeof x==='string'&&x.length>0&&x.length<=1024&&!/[\u0000-\u001f\u007f]/.test(x)
const uint32=x=>Number.isInteger(x)&&x>=0&&x<=0xffffffff
const check=(ok,message)=>{if(!ok)throw new TypeError(message)}

export function adaptActorObservation(packet){
 check(exact(packet,['schema','sourceSchema','campaign','branch','generationKey',
  'actor','phase','tick','observations']),'closed actor packet schema required')
 check(packet.schema===ACTOR&&packet.sourceSchema===HEARING,'unsupported schema; do not supply hearing journal')
 check(string(packet.campaign)&&string(packet.branch)&&string(packet.generationKey),'invalid provenance')
 check(packet.actor==='Iona'&&packet.phase==='seal-hearing'&&uint32(packet.tick),'unsupported actor or phase')
 const xs=packet.observations
 check(Array.isArray(xs)&&[2,3].includes(xs.length),'expected claim, optional ledger, ruling')
 check(xs.every(x=>string(x?.id)&&uint32(x?.tick)&&x.tick<=packet.tick&&x.witness===packet.actor),'invalid observation provenance')
 check(new Set(xs.map(x=>x.id)).size===xs.length,'duplicate receipt')
 check(xs.every((x,i)=>!i||x.tick>=xs[i-1].tick),'future/reordered observation')
 const [claim]=xs, ruling=xs.at(-1)
 check(exact(claim,['id','tick','kind','source','witness','claim','verified'])&&
  claim.kind==='claim-received'&&claim.source==='ember'&&claim.claim==='theft'&&
  claim.verified===false,'unverified received claim required')
 check(exact(ruling,['id','tick','kind','source','witness','policy'])&&
  ruling.kind==='ruling'&&ruling.source==='self'&&ruling.tick===packet.tick&&
  ['admit','embargo'].includes(ruling.policy),'ruling required')
 let ledger=null
 if(xs.length===3){
  ledger=xs[1]
  check(exact(ledger,['id','tick','kind','source','witness','verified','record'])&&
   ledger.kind==='ledger-received'&&ledger.source==='archive'&&ledger.verified===true,'authenticated ledger receipt required')
  const r=ledger.record
  check(exact(r,['sourceId','act','lair','dead','rule'])&&string(r.sourceId)&&r.act===3&&
   [0,1].includes(r.lair)&&uint32(r.dead)&&r.dead>0&&[0,1].includes(r.rule),'invalid archive record')
 }
 check(ruling.policy===(ledger?'admit':'embargo'),'ruling inconsistent with supplied canonical hearing')
 // Received an allegation is not the same as witnessed the alleged act.
 // Model-visible facts are typed, not authored prose or hidden simulator labels.
 const notes=[{kind:'reported-allegation',source:claim.source,claim:claim.claim,verified:false}]
 if(ledger){
  const {act,lair,dead,rule}=ledger.record
  notes.push({kind:'received-ledger',source:ledger.source,verified:true,act,lair,dead,rule})
 }
 notes.push({kind:'own-ruling',policy:ruling.policy})
 const modelInput={actor:packet.actor,phase:packet.phase,tick:packet.tick,notes}
 const prompt=[packet.actor+' | '+packet.phase+' | tick '+packet.tick,
  ...notes.map(n=>JSON.stringify(n)), '', 'Account:', ''].join('\n')
 // Generation seed must be shared across sibling histories. Keep all
 // physical/campaign/branch IDs, even receipt IDs, outside model input.
 const seed=(BigInt('0x'+hash([packet.generationKey,'account']).slice(0,16))>>1n).toString()
 return {schema:OUTPUT,modelInput,inputHash:hash(modelInput),prompt,samplingSeed:seed,
  provenance:{actorPacketHash:hash(packet),sourceSchema:packet.sourceSchema,
   campaign:packet.campaign,branch:packet.branch,generationKey:packet.generationKey,
   receiptIds:xs.map(x=>x.id),ledgerId:ledger?.record.sourceId??null}}
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
 const raw=JSON.parse(readFileSync(0,'utf8'))
 const output=Array.isArray(raw)?raw.map(adaptActorObservation):adaptActorObservation(raw)
 console.log(JSON.stringify(output,null,2))
}
