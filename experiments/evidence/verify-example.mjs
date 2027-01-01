// Bind model outputs to the exact two held-out exported Crownless actor
// packets. Neither the supplied labels nor external sidecars are authorities.
import fs from 'node:fs'
import {createHash} from 'node:crypto'
import {hash} from '../causality/events.mjs'
import {crownlessAuthority,packetize,preparePair,resolvePreparedPair,renderCompactPair} from './resolver.mjs'

const bytes=fs.readFileSync('experiments/causality/fixtures/crownless-observations.json')
if(createHash('sha256').update(bytes).digest('hex')!=='9762f2d3f1c09b6d920c803adfe762d3a66ccc55bcd6206c9402ca9afafb5ad1')
 throw new TypeError('pinned source mismatch')
const actors=JSON.parse(bytes)
const prepared=actors.map(actor=>{
 const authority=crownlessAuthority(actor,{trustedActorPacketHash:hash(actor)})
 const packet=packetize(authority,{aliasSeed:7,aliases:['A','B','C','D'],topicAliases:['M','N','O','P'],maxBytes:1024})
 const query={topic:packet.context.slots.find(x=>x.kind==='allegation').topic,
  roles:[{kind:'allegation',field:'claim',statuses:['reported']},{kind:'ledger',field:'dead',statuses:['verified']}]}
 return {actor,request:preparePair(packet,query,packet.bindingHash),compact:renderCompactPair(packet,query,packet.bindingHash,{padTo4:true})}
})
let rows
const args=process.argv.slice(2)
if(args.length===2)rows=[{id:'direct',before:args[0],after:args[1]}]
else if(args.length===1&&args[0]==='--stdin')rows=JSON.parse(fs.readFileSync(0,'utf8'))
else throw new TypeError('Supply two quoted labels, or --stdin JSON array [{id,before,after}]')
if(!Array.isArray(rows)||rows.length>128)throw new TypeError('bounded result batch required')
const results=rows.map(row=>{
 if(!row||Object.keys(row).sort().join('|')!=='after|before|id'||
    typeof row.id!=='string'||typeof row.before!=='string'||typeof row.after!=='string')
  throw new TypeError('expected id, before, after strings')
 const cases=prepared.map(({actor,request,compact},i)=>{
  const reply=i?row.after:row.before
  const result=resolvePreparedPair(request,{requestHash:request.requestHash,reply})
  const correct=i?result.status==='abstained'&&result.appropriate:result.status==='resolved'
  return {branch:actor.branch,prompt:compact.prompt,reply,result,correct}
 })
 return {id:row.id,cases,correct:cases.every(c=>c.correct)}
})
console.log(JSON.stringify({schema:'zero.evidence.pointer-verification/v1',results},null,2))
