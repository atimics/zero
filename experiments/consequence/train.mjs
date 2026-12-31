import {readFileSync} from 'node:fs'
import {simulate} from '../../docs/world.mjs'
import {bins,fields,encode,score} from '../../docs/impact.mjs'

const lives=JSON.parse(readFileSync('docs/lives.json'))
const horizon=12
// Paired simulations start at birth. The target measures cumulative
// divergence, including changes in ownership. It does not isolate the
// causal effect of removing an individual memory at the scoring date.
function *observations(first,last,stride){
 for(let seed=first;seed<=last;seed++)for(const books of lives)for(const book of books){
  const world=simulate(book,seed),without=simulate(book,seed,{memory:false})
  const actions=months=>months.map(rows=>new Map(rows.map(r=>[r.object,r.action])))
  const a=actions(world),b=actions(without)
  if(a.length!==b.length)throw Error('Unpaired worlds')
  for(let t=0;t+horizon<a.length;t+=stride){
   yield world[t].map(row=>{
    let delta=0
    for(let k=t+1;k<=t+horizon;k++){
     // No action in both worlds is agreement, absence in just one differs.
     delta+=Number(a[k].get(row.object)!==b[k].get(row.object))
    }
    return {row,y:delta/horizon}
   })
  }
 }
}

// Histogram gradient boosting. Fixed training order and splits make the
// artifact reproducible. Fit one shallow tree per residual update.
const x=[],labels=[]
for(const group of observations(2,7,3))for(const {row,y} of group){
 x.push(encode(row))
 labels.push(y)
}
const n=labels.length,mean=labels.reduce((a,b)=>a+b,0)/n
const model={fields,bins,horizon,examples:n,mean,trees:[]}
const residual=Float64Array.from(labels,y=>y-mean)
const ids=Uint32Array.from({length:n},(_,i)=>i)
const columns=fields.map((_,k)=>Uint8Array.from(x,r=>r[k]))
const minLeaf=64,rate=.23
function grow(start,end,depth){
 const size=end-start
 let total=0
 for(let i=start;i<end;i++)total+=residual[ids[i]]
 let gain=1e-8,key=-1,cut=0
 if(depth&&size>=2*minLeaf){
  const sums=new Float64Array(bins),counts=new Uint32Array(bins)
  for(let k=0;k<columns.length;k++){
   sums.fill(0)
   counts.fill(0)
   const col=columns[k]
   for(let i=start;i<end;i++){
    const id=ids[i],j=col[id]
    counts[j]++
    sums[j]+=residual[id]
   }
   let l=0,s=0
   for(let j=0;j<bins-1;j++){
    l+=counts[j]
    s+=sums[j]
    if(l<minLeaf||size-l<minLeaf)continue
    const g=s*s/l+(total-s)**2/(size-l)-total*total/size
    if(g>gain){gain=g;key=k;cut=j}
   }
  }
 }
 if(key===-1){
  const value=rate*total/size
  for(let i=start;i<end;i++)residual[ids[i]]-=value
  return value
 }
 let mid=start
 for(let i=start;i<end;i++){
  const id=ids[i]
  if(columns[key][id]>cut)continue
  ids[i]=ids[mid]
  ids[mid++]=id
 }
 return [key,cut,grow(start,mid,depth-1),grow(mid,end,depth-1)]
}
for(let round=0;round<20;round++)model.trees.push(grow(0,n,3))

// Score one decision per year on unseen seeds to avoid overlapping targets.
// Average over top-score ties. Also report a trained constant for calibration.
let rows=0,decisions=0,mse=0,constant=0
const picks={learned:0,attachment:0,pain:0,uniform:0,oracle:0}
for(const group of observations(8,9,horizon)){
 for(const item of group){
  const {row,y}=item
  item.learned=score(model,row)
  item.attachment=row.attachment
  item.pain=row.pain
  item.uniform=0
  item.oracle=y
  mse+=(item.learned-y)**2
  constant+=(mean-y)**2
  rows++
 }
 if(group.length<2)continue
 decisions++
 for(const k of Object.keys(picks)){
  const best=Math.max(...group.map(o=>o[k]))
  const top=group.filter(o=>o[k]===best)
  picks[k]+=top.reduce((a,b)=>a+b.y,0)*horizon/top.length
 }
}
for(const k in picks)picks[k]/=decisions
console.error(JSON.stringify({training:n,rows,decisions,rmse:Math.sqrt(mse/rows),
 constantRMSE:Math.sqrt(constant/rows),meanChangedMonths:picks},null,2))
console.log(JSON.stringify(model))
