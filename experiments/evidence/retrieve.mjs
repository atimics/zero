// Default opt-in entry point: deterministic verified local evidence,
// independent of any model pointer proposal.
import fs from 'node:fs'
import {createHash} from 'node:crypto'
import {pathToFileURL} from 'node:url'
import {hash} from '../causality/events.mjs'
import {crownlessAuthority,packetize,retrievePair} from './resolver.mjs'

export function retrieveHearing(actorPacket,trustedActorPacketHash){
 const authority=crownlessAuthority(actorPacket,{trustedActorPacketHash})
 const packet=packetize(authority,{aliasSeed:7,aliases:['A','B','C','D'],topicAliases:['M','N','O','P'],maxBytes:1024})
 const query={topic:packet.context.slots.find(x=>x.kind==='allegation')?.topic,
  roles:[{kind:'allegation',field:'claim',statuses:['reported']},{kind:'ledger',field:'dead',statuses:['verified']}]}
 const witnessRecord=retrievePair(packet,query,packet.bindingHash)
 // Only witnessRecord.narrative is downstream language input. Stable receipt
 // IDs, binding and adjudication remain host metadata, never model facts.
 return witnessRecord
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
 const args=process.argv.slice(2)
 let records
 if(args.length===0){
  const bytes=fs.readFileSync('experiments/causality/fixtures/crownless-observations.json')
  if(createHash('sha256').update(bytes).digest('hex')!=='9762f2d3f1c09b6d920c803adfe762d3a66ccc55bcd6206c9402ca9afafb5ad1')
   throw new TypeError('pinned source mismatch')
  records=JSON.parse(bytes).map(actor=>retrieveHearing(actor,hash(actor)))
 }else if(args.length===2&&args[0]==='--trusted-actor-hash'){
  records=[retrieveHearing(JSON.parse(fs.readFileSync(0,'utf8')),args[1])]
 }else throw new TypeError('Use pinned demo, or --trusted-actor-hash EXPECTED with trusted actor packet on stdin')
 console.log(JSON.stringify({records},null,2))
}
