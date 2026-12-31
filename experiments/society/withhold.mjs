import fs from 'node:fs'
import {data} from './input.mjs'
import {run} from '../../docs/authorship.mjs'
import assert from 'node:assert/strict'
const read=path=>JSON.parse(fs.readFileSync(path))
const policy=read('docs/patronage.json')
const rows=[]
for(const {works,branch,seed} of read('experiments/society/first111.json')){
 const mera=works.at(-1)
 const omit=works.findIndex(w=>w.author===mera.citation)
 if(omit<0)continue
 const other=run(data,data.lives[branch],seed,policy,{omit})
 assert.ok(other.every(w=>!w.read.includes(mera.citation)))
 const changed=works.filter((w,i)=>i>omit&&other[i].text!==w.text).map(w=>w.author)
 rows.push({branch,withheld:mera.citation,remaining:works.length-1-omit,changed,alternativeCitation:other.at(-1).citation})
}
console.log(JSON.stringify(rows,null,2))
