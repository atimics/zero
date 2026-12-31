import assert from 'node:assert/strict'
import test from 'node:test'
import fs from 'node:fs'
import {data} from '../society/input.mjs'
import {createSociety} from '../../docs/circulation.mjs'
import {run} from '../../docs/authorship.mjs'
const model=JSON.parse(fs.readFileSync('docs/patronage.json'))
test('reader reactions depend on actual words, including silence',()=>{
 const outcomes=['','blood fought sealed','loved shared mended','wound secret enemy'].map(text=>{
  const society=createSociety(data.lives[0],5)
  const {reward,events}=society.publish(0,text)
  if(!text){
   assert.equal(events.length,0)
   assert.equal(society.shelf(4).length,0)
  }
  return reward
 })
 assert.equal(outcomes[0],0)
 assert.ok(new Set(outcomes).size>=3)
})
test('only accessible works can influence successors',()=>{
 const books=data.lives[0].map(({final,plan,...b})=>b)
 const works=run(data,books,34,model)
 const without=run(data,books,34,model,{omit:2})
 assert.deepEqual(works.slice(0,2).map(w=>w.text),without.slice(0,2).map(w=>w.text))
 assert.equal(without[2].text,'')
 assert.ok(without.every(w=>!w.read.includes(works[2].author)))
 assert.ok(works.some((w,i)=>i>2&&w.text!==without[i].text))
 const earlier=new Set()
 for(const w of works){
  assert.ok(w.read.every(a=>earlier.has(a)))
  if(w.citation){
   assert.ok(w.read.includes(w.citation))
   assert.ok(works.find(v=>v.author===w.citation).year<w.year)
  }
  assert.ok(w.text.length>0)
  assert.doesNotMatch(w.text,/undefined|NaN|null/)
  earlier.add(w.author)
 }
 assert.ok(works.some(w=>w.descendants>0))
})
