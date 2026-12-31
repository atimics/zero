import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
test('ZERO browser runtimes are available', () => {
  for (const name of ['index.html','model.litq8','literary.wasm']) assert.ok(fs.statSync('docs/'+name).size)
})
import {household,reply,names,recall} from '../../docs/memory.mjs'
const data=Object.fromEntries(['lives','reader','diction','grammar','weights','spoken','context','dwell','links'].map(k=>[k,JSON.parse(fs.readFileSync('docs/'+k+'.json'))]))
test('all 32 records can talk and write from their own timeline',()=>{
 for(const [branch,books] of data.lives.entries()){
  assert.equal(books.length,16)
  for(const [i,b] of books.entries()){
   const items=household(data,branch,i,1)
   assert.equal(items.length,7)
   for(const o of items){
    assert.ok(o.traces.every(t=>t.year<=b.year))
    assert.ok(o.score>0 && o.score<1)
    const msg=reply(data,b,items,'tell me about the '+o.id)
    assert.equal(msg.id,o.id)
    assert.doesNotMatch(msg.text,/undefined|NaN/)
   }
   const verse=reply(data,b,items,'the cup',[],'compose').text
   assert.ok(verse.includes('\n'))
   assert.doesNotMatch(verse,/undefined|NaN/)
  }
 }
})
test('same usage, absence can change recall',()=>{
 const features={shared:.5,uses:.7,absence:0,inheritance:0,recency:.2,conflict:0}
 assert.ok(recall(data.weights,{...features,absence:1})>recall(data.weights,features))
})
test('incoming and outgoing letters, thread and both histories',()=>{
 const run=(i,p,t=0,h=[])=>reply(data,data.lives[t][i],household(data,t,i,1),p,h)
 assert.match(run(15,'the letter').text,/I wrote to Maud/)
 assert.match(run(12,'the letter').text,/Etta wrote to me/)
 assert.notEqual(run(15,'my land').text,run(15,'my land',1).text)
 assert.match(run(15,'what did I ask?',0,[{prompt:'my tea'}]).text,/my tea/)
})
test('a name can be recalled only inside its conversation',()=>{
 const b=data.lives[0][15],o=household(data,0,15,1)
 const h=[{prompt:'Call me Lark'}]
 assert.match(reply(data,b,o,'what is my name?',h).text,/Lark/)
 assert.doesNotMatch(reply(data,b,o,'what is my name?').text,/Lark/)
})
test('direct questions survive manuscript omission, optional disclosures remain gated',()=>{
 const b=data.lives[0][12],items=household(data,0,12,1)
 for(const head of ['open','mention']){
  const muted={...data,dwell:{...data.dwell,[head]:{bias:-100}}}
  const turn=reply(muted,b,items,'the letter')
  assert.ok(turn.text.includes('Etta wrote to me'))
  const object=reply(muted,b,items,'the cup')
  assert.ok(object.voiced.every(x=>!x.startsWith('shared:')&&!x.startsWith('event:')))
 }
 const plain=reply(data,b,items,'the letter')
 assert.ok(plain.text)
 const short={...data,dwell:{...data.dwell,length:{other:[1,0],self:[1,0]}}}
 assert.equal(reply(short,b,items,'the letter').text.split('.').length,2)
 assert.equal(reply(data,b,items,'interstellar quasar').silent,true)
 assert.deepEqual(reply(data,{...b,plan:[],final:[]},items,'the letter'),plain)
})
test('listeners, silent turns and chronological follow-ups',()=>{
 const b=data.lives[0][12],items=household(data,0,12,1)
 const ask=(p,h=[],l='visitor')=>reply(data,b,items,p,h,'chat',l)
 assert.match(ask('the letter',[],'Etta Peverell').text,/You wrote to me/)
 const no=ask('quasar')
 assert.equal(no.focus,-1)
 assert.equal(ask('what happened next?',[{prompt:'quasar',...no}]).text,'')
 const start=ask('letter')
 const after=ask('what happened next?',[{prompt:'letter',...start}])
 assert.ok(after.year>start.year)
 const other=data.lives[0][14]
 assert.equal(reply(data,other,household(data,0,14,1),'peace').year,94)
})
