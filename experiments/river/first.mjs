import {data} from './input.mjs'
import {publishWorld} from '../../docs/river.mjs'
import fs from 'node:fs'
import assert from 'node:assert/strict'
const {record}=JSON.parse(fs.readFileSync('docs/testimony.json'))
const editions=data.lives.map((books,branch)=>{
 assert.equal(books[15].author,'Mera Rillbank')
 const works=publishWorld(data,books,1,record)
 return {branch,seed:1,works}
})
console.log(JSON.stringify(editions))
