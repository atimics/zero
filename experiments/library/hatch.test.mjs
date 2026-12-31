import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import {data} from '../river/input.mjs'
import {cycles} from '../../docs/nest.mjs'
import {caseFor,decide} from '../../docs/recant.mjs'
import {edition} from '../../docs/hatch.mjs'
const inputs={...data}
for(const k of ['testimony','errata'])inputs[k]=JSON.parse(fs.readFileSync('docs/'+k+'.json'))
test('Independent accounts share a physical history and a single eyewitness',()=>{
 for(const books of inputs.lives)for(let seed=2;seed<12;seed++){
  const history=cycles(books,seed)
  assert.equal(history.length,4)
  for(const {state,voices} of history){
   assert.equal(voices.dragon.some(c=>c.verb==='broke'),state.hatch)
   const reports=Object.values(voices).flat().filter(c=>c.verb==='rescued')
   assert.equal(reports.length,4)
   assert.deepEqual(reports.filter(c=>c.witness).map(c=>c.subject),[state.rescuer])
  }
 }
})
test('Audit outcome cannot select an alternative or change its score',()=>{
 const books=inputs.lives[0],w={patron:'crown',evidence:[{side:'crown',verb:'rescued',subject:'the king’s men'}],read:[],events:[]}
 const h=cycles(books,7)
 const a=caseFor(books,7,15,w,h)
 h[3].state.rescuer='unknown'
 const b=caseFor(books,7,15,w,h)
 assert.deepEqual(a.x,b.x)
 assert.equal(a.candidate,b.candidate)
 assert.equal(decide(inputs.errata.model,a),decide(inputs.errata.model,b))
})
test('Every reviewed author preserves a public decision',()=>{
 for(const books of inputs.lives){
  const ed=edition(inputs,books,6)
  assert.equal(ed.notices.length,16)
  for(const a of ed.notices)assert.equal(a.published,!!a.text)
  for(const y of ed.years)for(const text of Object.values(y.texts)){
   assert.match(text,/rescued/)
   assert.doesNotMatch(text,/undefined/)
  }
 }
})
