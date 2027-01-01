import fs from 'node:fs'
import {data} from '../river/input.mjs'
import {runPaired,compare} from './events.mjs'
const {record}=JSON.parse(fs.readFileSync('docs/testimony.json'))
const rows=[]
for(let seed=1000;seed<1128;seed++){
 const pair=runPaired(data,{seed,model:record})
 const metrics=compare(pair)
 rows.push({seed,...metrics})
}
const sum=f=>rows.reduce((n,r)=>n+Number(f(r)),0)
console.log(JSON.stringify({scope:'128 fresh schedule seeds; same biographies; not independent authors',
 worlds:rows.length,available:sum(r=>r.sourceCopyAvailable),observationDivergence:sum(r=>r.changedObservations.length>0),
 textDivergence:sum(r=>r.changedTexts.length>0),changedManuscripts:sum(r=>r.changedTexts.length),
 meraChanged:sum(r=>r.changedTexts.some(s=>s.endsWith('Mera Rillbank'))),
 independentConvergence:sum(r=>r.independentConverges),rows},null,2))
