import test from 'node:test'
import assert from 'node:assert/strict'
import {data} from '../river/input.mjs'
import {cycles} from '../../docs/nest.mjs'
import {tongues} from '../../docs/lexicon.mjs'
import {realize} from '../../docs/say.mjs'
import {manuscripts} from '../../docs/tongues.mjs'
import fs from 'node:fs'
test('No present answers or future observations in the translator',()=>{
 const h=cycles(data.lives[0],17)
 const notes=tongues(h,17)
 assert.deepEqual(notes.slice(0,2),tongues(h.slice(0,2),17))
 for(const claims of Object.values(h[3].voices))for(const c of claims)c.verb='mourned'
 const read=y=>Object.values(y.voices).flatMap(v=>v.lexicon.map(t=>[t.guess,t.baseline]))
 assert.deepEqual(read(notes[3]),read(tongues(h,17)[3]))
})
test('Omitted priors score like explicit zero regardless of slot names',()=>{
 const fact={actor:{type:'S',form:'the river'},action:{type:'V',form:'took'},patient:{type:'O',form:'loss'}}
 const expected=realize(data,Object.fromEntries(Object.entries(fact).map(([k,t])=>[k,{...t,prior:0}])),()=>.5)
 assert.equal(realize(data,fact,()=>.5),expected)
 assert.equal(realize(data,{event:fact.action,actor:fact.actor,patient:fact.patient},()=>.5),expected)
})
test('One keeper per copy, contributions in time order, grounded interpretations',()=>{
 const inputs={...data}
 for(const k of ['testimony','readings'])inputs[k]=JSON.parse(fs.readFileSync('docs/'+k+'.json'))
 for(const books of data.lives){
  const h=cycles(books,9)
  const owners=new Map()
  for(const [i,y] of manuscripts(inputs,books,9).entries()){
   const used=new Set()
   for(const [k,v] of Object.entries(y.voices)){
    const id=v.paper.record.source
    assert.ok(!used.has(id));used.add(id)
    if(owners.has(id))assert.equal(k,owners.get(id))
    owners.set(id,v.paper.route[1])
    assert.equal(v.history.at(-1).year,y.year)
    assert.ok(h[i].voices[k].some(c=>c.id===v.term.id))
    assert.ok(v.line.toLowerCase().includes(v.term.sense))
    assert.ok(v.line.toLowerCase().includes(v.term.word))
   }
  }
 }
})
