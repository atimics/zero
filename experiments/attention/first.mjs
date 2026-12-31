import {notice} from '../../docs/notice.mjs'
import {encode} from '../../docs/interior.mjs'
import fs from 'node:fs'
const data=Object.fromEntries('lives spoken context interior prose attention'.split(' ').map(k=>[k,JSON.parse(fs.readFileSync('docs/'+k+'.json'))]))
import assert from 'node:assert/strict'
const pages=data.lives.map((books,branch)=>{
 const b=books[15]
 assert.equal(b.author,'Mera Rillbank')
 assert.equal(b.year,95)
 const page=notice(data,b,encode(b,1,data.interior),1)
 return {branch,author:b.author,year:b.year,listener:'visitor',seed:1,...page}
})
console.log(JSON.stringify(pages,null,2))
