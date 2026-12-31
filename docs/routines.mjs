import {stream} from './table.mjs'

// A pair of objects, their use, the resulting change and the resting state.
export function inventory(oats){
 return [
  ['pillow','turned','creased','smooth','bed','linen'],
  ['blanket','folded','folded','unfolded','bed','wool'],
  ['candle','lit','shorter','unlit','sill','wax'],
  ['basin','filled','full','empty','bench','clay'],
  ['towel','used','damp','dry','peg','linen'],
  ['comb','used','tangled','clean','shelf','bone'],
  ['boot','laced','laced','open','step','leather'],
  ['cloak','fastened','buttoned','open','hook','wool'],
  ['chair','pulled out','away from the table','in place','floor','oak'],
  ['napkin','used','creased','smooth','table','linen'],
  [oats?'bowl':'plate','emptied','empty','untouched','table','clay'],
  [oats?'spoon':'knife','used','dirty','clean','table',oats?'wood':'steel'],
  ['cup','lifted','wet','dry','table','clay'],
  ['needle','threaded','threaded','bare','cushion','steel'],
  ['book','opened','open','closed','shelf','leather'],
  ['pen','dipped','black','dry','desk','quill']
 ]
}
export const features=['bias','practice','shared','recent','last','change','gap','habit','stress','ache','season','regularity','solo','prior']
export function *calendar(book,days,seed){
 const items=inventory(days[0].dish==='oats')
 const random=stream([seed,book.author,'routines'].join('|'))
 const states=items.map(()=>({rate:.28+.7*random(),coupling:random(),season:random(),mine:0,other:0}))
 let guest
 for(const d of days){
  const rows=[]
  for(const [id,s] of states.entries()){
   if(guest!==d.guest)Object.assign(s,{past:[],other:0,last:null,uses:0})
   const phase=Math.cos(2*Math.PI*(d.month/12-s.season))
   const daily=s.rate+.18*phase
   const mine=random()<daily
   const together=random()<s.coupling
   const other=!!d.present&&(together?mine:random()<daily)
   const past=s.past
   const shared=mine&&other
   const broken=!!d.guest&&mine&&!other&&s.last!==null
   const row={t:d.t,id,item:items[id],mine,other,shared,broken,guest:d.guest,
    last:s.last,uses:s.uses,wear:[s.mine+=+mine,s.other+=+other]}
   if(broken){
    const avg=(k,n=12)=>past.slice(-n).reduce((a,p)=>a+Number(p[k]),0)/n
    row.x=[1,avg('mine'),avg('shared'),avg('broken',6),avg('broken',2),
     avg('broken',3)-avg('broken',12),Math.min(1,(d.t-s.last)/12),
     d.habit,d.stress,d.ache,phase,avg('mine',3),+!d.present,avg('broken')]
   }
   if(shared){s.last=d.t;s.uses++}
   past.push(row)
   if(past.length>12)past.shift()
   rows.push(row)
  }
  guest=d.guest
  yield rows
 }
}
export function probability(w,x){
 let z=0
 for(let i=0;i<x.length;i++)z+=x[i]*w[i]
 return 1/(1+Math.exp(-z))
}
export function forecast(model,row){
 const once=probability(model.once,row.x)
 const often=Math.min(once,probability(model.often,row.x))
 return {once,often,score:once+often,depth:often>=.5?'page':once>=.5?'sentence':'silence'}
}
export function attend(model,rows){
 return rows.filter(r=>r.broken).map(r=>({...r,...forecast(model,r)}))
  .sort((a,b)=>b.score-a.score||b.t-a.t||a.id-b.id)
}
