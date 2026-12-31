import {data} from './data.mjs'
import {readLife,trace} from '../../docs/kept.mjs'
import assert from 'node:assert/strict'
const paired=data.lives.map((books,branch)=>{
 const book=books[15]
 assert.equal(book.author,'Mera Rillbank')
 const life=readLife(data,book,1)
 const rows=trace(life,life.folio.object)
 return {author:book.author,year:book.year,seed:1,listener:'visitor',branch,
  ...life.folio,estimate:life.estimate,changed:rows.filter(x=>x.changed).length}
})
console.log(JSON.stringify(paired,null,2))
