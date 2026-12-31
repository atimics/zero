import {household,reply} from '../../docs/memory.mjs'
import {audiences} from '../../docs/say.mjs'
import fs from 'node:fs'
import assert from 'node:assert/strict'
const data=Object.fromEntries('lives reader diction grammar weights spoken context dwell links interior'.split(' ').map(k=>[k,JSON.parse(fs.readFileSync('docs/'+k+'.json'))]))
const stats={records:0,spontaneous:0,changedRecall:0,changedText:0,thermal:0,consistent:0,places:0}
const neutral={...data,interior:{thermal:{},touch:{},place:{},feeling:{}}}
for(const [branch,books] of data.lives.entries())for(let i=12;i<16;i++)for(let seed=33;seed<=48;seed++){
 const b=books[i]
 const items=household(data,branch,i,seed)
 const days=items.find(x=>x.id==='cup').days
 const prompt='What did you have for breakfast?'
 const msg=reply(data,b,items,prompt)
 const other=reply(neutral,b,household(neutral,branch,i,seed),prompt)
 stats.records++
 stats.spontaneous+=+!!msg.channel
 stats.changedRecall+=+(msg.channel!==other.channel||msg.morning!==other.morning)
 stats.changedText+=+(msg.text!==other.text)
 const place=reply(data,b,items,'Where did they sit?')
 const seat=days[place.morning]
 if(seat?.present&&place.text.includes(seat.place)&&place.text.includes(seat.guest.split(' ')[0]))stats.places++
 const touch=reply(data,b,items,'What did the rim feel like?',[{...place,prompt:'Where did they sit?'}])
 if(seat&&touch.morning===place.morning&&touch.text.includes({smooth:'smooth',turned:'edge',caught:'lip'}[seat.touch]))stats.consistent++
 const hot=reply(data,b,items,'Was the milk warm?')
 const now=days.at(-1)
 if(hot.morning===239&&hot.text.toLowerCase().includes(now.dish)&&hot.text.includes(now.thermal))stats.thermal++
}
console.log(JSON.stringify(stats,null,2))
