import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
test('ZERO browser runtimes are available', () => {
  for (const name of ['index.html','model.litq8','literary.wasm']) assert.ok(fs.statSync('docs/'+name).size)
})
import {household,reply,names,recall} from '../../docs/memory.mjs'
const data=Object.fromEntries(['lives','reader','diction','grammar','weights','spoken','context','dwell','links','interior','prose'].map(k=>[k,JSON.parse(fs.readFileSync('docs/'+k+'.json'))]))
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
import {mornings,encode,retrieve} from '../../docs/interior.mjs'
test('paired physical randomness and strictly causal simulation',()=>{
 const [a,z]=data.lives
 for(let i=0;i<4;i++)assert.deepEqual(mornings(a[i],1),mornings(z[i],1))
 const early=b=>mornings(b,1).filter(d=>d.year<58)
 assert.deepEqual(early(a[8]),early(z[8]))
 const b=a[12],days=encode(b,1,data.interior)
 assert.equal(days.length,240)
 const day=retrieve(days,'place',null,null,[],'visitor')
 assert.ok(day.present)
 assert.equal(retrieve(days,'touch',null,{morning:day.t},[],'visitor'),day)
 assert.equal(retrieve(days.filter(d=>!d.present),'place',null,null,[],'visitor'),undefined)
 assert.ok(days.filter(d=>d.present).every(d=>d.place===day.place))
 assert.notDeepEqual(mornings(b,1),mornings(b,2))
})
test('a guest must have attended, non-existent milk cannot be recalled',()=>{
 for(const [t,books] of data.lives.entries()){
  for(const i of [8,11,12,14]){
   const b=books[i],items=household(data,t,i,1)
   const turn=reply(data,b,items,'Was the milk warm?')
   const d=items.find(o=>o.id==='cup').days[turn.morning]
   assert.equal(turn.morning,239)
   assert.ok(turn.text.toLowerCase().includes(d.dish))
   assert.ok(turn.text.toLowerCase().includes(d.thermal))
   assert.equal(/milk/i.test(turn.text),d.dish==='milk')
   const guest=reply(data,b,items,'Where did they sit?')
   assert.ok(items.find(o=>o.id==='cup').days[guest.morning].present)
  }
 }
})

import {writePage} from '../../docs/page.mjs'
test('page uses one absence with only earlier company and declines without absence',()=>{
 const texts=new Set()
 for(const books of data.lives)for(const b of books.slice(0,15)){
  const days=encode(b,1,data.interior)
  assert.equal(writePage(data,b,days.map(d=>({...d,lapse:false})),1),null)
  const p=writePage(data,b,days,1)
  if(!p){assert.ok(!days.some(d=>d.lapse));continue}
  assert.ok(days[p.t].lapse&&!days[p.t].present)
  for(const x of p.paragraphs){
   if(x.section==='company')assert.ok(x.t<p.t&&days[x.t].present&&days[x.t].guest===days[p.t].guest)
   else assert.equal(x.t,p.t)
  }
  assert.doesNotMatch(p.text,/undefined|NaN|null|\bknifes\b/)
  texts.add(p.text)
 }
 assert.ok(texts.size>=8)
})

import {calendar,attend,forecast} from '../../docs/routines.mjs'
import {notice} from '../../docs/notice.mjs'
test('notice has no access to future recall, names or preferred objects',()=>{
 data.attention=JSON.parse(fs.readFileSync('docs/attention.json'))
 const b=data.lives[0][12],days=encode(b,1,data.interior)
 const rows=[...calendar(b,days,1)]
 const t=rows.findIndex((rs,i)=>i>20&&rs.filter(r=>r.broken).length>=2)
 assert.ok(t>0)
 const r=attend(data.attention,rows[t])
 const cut=days.slice(0,t+1).map(d=>({...d,recall:null}))
 assert.deepEqual(attend(data.attention,[...calendar(b,cut,1)].at(-1)),r)
 const swapped=attend(data.attention,rows[t].map(row=>({...row,item:['x']})).reverse())
 assert.deepEqual(swapped.map(x=>x.score),r.map(x=>x.score))
 const a=r[0],z=r.at(-1)
 assert.ok(a.score>z.score)
 assert.equal(attend(data.attention,[{...a,x:z.x},{...z,x:a.x}])[0].id,z.id)
 assert.equal(notice(data,b,days,1,'visitor',0),null)
 assert.deepEqual(notice(data,b,days,1,'visitor',t),notice(data,b,cut,1,'visitor',t))
 const depths=new Set()
 for(const day of rows)for(const row of day)if(row.broken)depths.add(forecast(data.attention,row).depth)
 assert.equal(depths.size,3)
})
test('notice carries the selected evidence into the prose',()=>{
 data.attention=JSON.parse(fs.readFileSync('docs/attention.json'))
 for(const books of data.lives)for(const b of books.slice(0,15)){
  const days=encode(b,1,data.interior)
  const page=notice(data,b,days,1)
  if(!page)continue
  assert.ok(page.last<page.t)
  assert.ok(page.paragraphs.every(p=>p.t<=page.t))
  if(page.depth==='silence')assert.equal(page.text,'')
  else assert.ok(page.text.includes(page.object))
  assert.doesNotMatch(page.text,/undefined|NaN|null/)
 }
})
