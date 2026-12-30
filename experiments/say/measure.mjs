import {household,reply} from '../../docs/memory.mjs'
import fs from 'node:fs'
const data=Object.fromEntries('reader diction grammar weights spoken context'.split(' ').map(k=>[k,JSON.parse(fs.readFileSync('docs/'+k+'.json'))]))
const books=JSON.parse(fs.readFileSync(process.argv[2]))
data.lives=Array.from({length:8},(_,i)=>books.slice(i*16,i*16+16))
const prompt='What did you have for breakfast?'
const bare={...data,context:{},spoken:{...data.spoken,ng:{},position:{},words:{},food:{}}}
const results={records:0,food:0,swapped:0,differentFromLetter:0,learnedOrder:0,ablatedOrder:0}
const all=new Set(),openings=new Set()
const order=text=>/^I (had|took|tasted) \w+ (with|and) \w+\./.test(text)
for(const [t,group] of data.lives.entries())for(const [i,b] of group.entries()){
 const items=household(data,t,i,1)
 const text=reply(data,b,items,prompt).text
 all.add(text)
 openings.add(text.split('.')[0])
 results.records++
 const foods=b.estate<6?['water','bread']:b.dispute?['milk','bread']:['honey','oats']
 results.food+=Number(foods.every(x=>text.split('.')[0].toLowerCase().includes(x)))
 const other={...b,estate:10,dispute:!b.dispute}
 const swapped=reply(data,other,items,prompt).text
 results.swapped+=Number(other.dispute?/milk/i.test(swapped):/honey/i.test(swapped))
 results.differentFromLetter+=Number(text!==reply(data,b,items,'The letter').text)
 results.learnedOrder+=Number(order(text))
 results.ablatedOrder+=Number(order(reply(bare,b,items,prompt).text))
}
console.log(JSON.stringify({...results,distinct:all.size,openings:openings.size},null,2))
