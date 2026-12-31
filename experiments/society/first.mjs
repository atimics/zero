import {data} from './input.mjs'
import {run} from '../../docs/authorship.mjs'
import fs from 'node:fs'
import assert from 'node:assert/strict'
data.patronage=JSON.parse(fs.readFileSync('docs/patronage.json'))
const editions=data.lives.map((books,branch)=>{
 assert.equal(books[15].author,'Mera Rillbank')
 const works=run(data,books,1)
 return {branch,seed:1,works}
})
console.log(JSON.stringify(editions,null,2))
