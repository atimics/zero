import test from 'node:test'
import assert from 'node:assert/strict'
import {data} from '../consequence/data.mjs'
import {simulate} from '../../docs/world.mjs'
import {rank,score} from '../../docs/impact.mjs'
import {readLife,trace} from '../../docs/kept.mjs'
test('household state respects ownership, storage and paired memory control',()=>{
 let changes=0
 for(const b of data.lives.flat()){
  const world=simulate(b,8),control=simulate(b,8,{memory:false})
  const gone=new Set(),stored=new Set()
  assert.equal(world.length,240)
  for(const [t,rows] of world.entries()){
   assert.equal(rows.length,12-gone.size)
   assert.equal(new Set(rows.map(r=>r.object)).size,rows.length)
   for(const r of rows){
    assert.equal(r.t,t)
    assert.ok(!gone.has(r.object))
    if(stored.has(r.object))assert.ok(['keep','recover'].includes(r.action))
    if(r.action==='hide')stored.add(r.object)
    if(r.action==='recover')assert.ok(stored.delete(r.object))
    if(['sell','lose','give'].includes(r.action))gone.add(r.object)
    if(['share','give'].includes(r.action))assert.ok(r.present&&r.person)
    changes+=Number(control[t].find(x=>x.object===r.object)?.action!==r.action)
   }
   for(const r of control[t])assert.equal(r.habit+r.pain+r.avoidance+r.attachment,0)
  }
 }
 assert.ok(changes>0)
})
test('ranking is blind to object and person, folios use witnessed events',()=>{
 for(const books of data.lives)for(const b of books.slice(0,15)){
  const life=readLife(data,b,1)
  const {world,folio}=life
  const r=rank(data.impact,world)[0]
  assert.equal(score(data.impact,{...r,object:'different',person:null,t:0}),r.score)
  assert.equal(folio.object,r.object)
  assert.equal(trace(life,r.object).length,240)
  assert.ok(folio.text.includes(r.object))
  assert.doesNotMatch(folio.text,/undefined|null|NaN/)
  for(const [i,p] of folio.paragraphs.entries()){
   assert.ok(world[p.t].some(e=>e.object===p.object&&e.action===p.action))
   if(i)assert.ok(folio.paragraphs[i-1].t<p.t)
  }
 }
})
