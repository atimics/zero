// Features shared by training and the browser. No plan, names or branch identifiers.
export const partner=(b,e)=>e.actor===b.author?e.target:e.actor
export const key=(b,e)=>partner(b,e)+'|'+Math.floor(e.year/5)
export function cues(b,events,focus){
 const x={bias:1,dispute:+b.dispute,estate:b.estate/10,future:+(b.role==='future'),
   size:events.length/3,richness:b.history.length/10}
 for(const e of events)x['has.'+e.kind]=1
 const e=focus||events.at(-1)
 x.age=(b.year-e.year)/20
 x.incoming=+(e.actor!==b.author)
 x.self=+(e.actor===e.target)
 if(focus){
  x['event.'+e.kind]=1
  x['by.'+e.kind]=x.incoming
 }
 return x
}
export function predict(w,x){
 let z=0
 for(const k in x)z+=(w[k]||0)*x[k]
 return 1/(1+Math.exp(-z))
}
export function windows(b){
 const map=new Map()
 for(const e of b.history){
  const id=key(b,e)
  if(!map.has(id))map.set(id,[])
  map.get(id).push(e)
 }
 return map
}
export const voice=s=>/^i\b/i.test(s.trim())?'self':'other'
export function survival(table,text){
 const row=table[voice(text)]
 const n=Math.min(row.length-1,text.trim().split(/\s+/).length)
 return row[n]/row[0]
}
