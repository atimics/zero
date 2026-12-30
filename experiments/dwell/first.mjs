import {household,reply} from '../../docs/memory.mjs'
import fs from 'node:fs'
import assert from 'node:assert/strict'
const data=Object.fromEntries('lives reader diction grammar weights spoken context dwell'.split(' ').map(k=>[k,JSON.parse(fs.readFileSync('docs/'+k+'.json'))]))
const prompt='What did you have for breakfast?'
const seed=1
const results=data.lives.map((books,branch)=>{
 const i=15,b=books[i]
 assert.equal(b.author,'Mera Rillbank')
 assert.equal(b.year,95)
 const objects=household(data,branch,i,seed)
 return {branch,author:b.author,year:b.year,seed,prompt,...{text:reply(data,b,objects,prompt,[]).text}}
})
console.log(JSON.stringify(results,null,2))
