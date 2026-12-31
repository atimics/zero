import {household,reply} from '../../docs/memory.mjs'
import {audiences} from '../../docs/say.mjs'
import fs from 'node:fs'
import assert from 'node:assert/strict'
const data=Object.fromEntries('lives reader diction grammar weights spoken context dwell links interior'.split(' ').map(k=>[k,JSON.parse(fs.readFileSync('docs/'+k+'.json'))]))
const results=[]
for(const [branch,books] of data.lives.entries()){
 const i=15,b=books[i],seed=1
 assert.equal(b.author,'Mera Rillbank')
 assert.equal(b.year,95)
 const objects=household(data,branch,i,seed)
 for(const listener of audiences(b)){
  const h=[]
  for(const prompt of ['What did you have for breakfast?','Why did you keep it?','What happened next?','Where did Maud sit?','What did the rim feel like?','Was the milk warm?','What did you feel?'])
   h.push({prompt,...reply(data,b,objects,prompt,h,'chat',listener)})
  results.push({branch,listener,seed,year:b.year,author:b.author,turns:h.map(({prompt,text,voiced,morning})=>({prompt,text,voiced,morning}))})
 }
}
console.log(JSON.stringify(results,null,2))
