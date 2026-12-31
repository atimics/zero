import test from 'node:test'
import assert from 'node:assert/strict'
import {data} from '../river/input.mjs'
import {chronicle} from '../../docs/wyrm.mjs'
import {createPress} from '../../docs/factions.mjs'
import {plan,publishWorld} from '../../docs/river.mjs'
import fs from 'node:fs'
const {record}=JSON.parse(fs.readFileSync('docs/testimony.json'))
test('truth label is inaccessible to the planner and the press',()=>{
 const books=data.lives[0],seed=35,press=createPress(books,seed)
 const facts=chronicle(books,seed)
 for(const [i,rows] of facts.entries()){
  const changed=rows.map(r=>({...r,truth:!r.truth}))
  const choose=xs=>plan(xs,press.audience(i),[],seed,books[i].author,record).map(r=>[r.c.id,r.c.subject,r.c.verb,r.score])
  assert.deepEqual(choose(rows),choose(changed))
  assert.ok(rows.every(r=>!r.witness||r.truth))
  assert.deepEqual(press.preview(i,'The river',rows),press.preview(i,'The river',changed))
 }
})
test('transmission requires a live route, contraband survives in closed worlds',()=>{
 for(const censor of [true,false]){
  const books=data.lives[0],seed=36
  const works=publishWorld(data,books,seed,record,{censor})
  const press=createPress(books,seed,{censor})
  let illicit=0
  for(const [i,w] of works.entries()){
   assert.equal(new Set(w.evidence.map(c=>c.id)).size,w.evidence.length)
   assert.doesNotMatch(w.text,/undefined|null|NaN/)
   assert.equal(press.preview(i,w.text,w.evidence).popularity,w.popularity)
   if(!censor)assert.ok(!w.forbidden&&!w.underground)
   for(const b of press.shelf(i)){
    assert.ok(b.id<i)
    assert.ok(b.claims.every(c=>!('truth' in c)&&!('witness' in c)))
    const source=works[b.id]
    assert.equal(source.text,b.text)
    assert.ok(source.events.some(e=>e.faction===b.via&&e.action===(b.forbidden?'smuggle':'copy')))
    if(b.forbidden)illicit++
   }
   press.publish(i,w.text,w.evidence)
   for(const c of w.evidence)if(c.costly)assert.ok(c.truth&&c.witness&&c.risk>=.6&&c.cost>0)
  }
  if(censor)assert.ok(illicit>0)
 }
})
