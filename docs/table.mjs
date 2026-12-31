// Expand only the chosen mornings. Stable household draws are independent
// of the branch. No dialogue, manuscript or words from the reader enter here.
export function stream(key){
 let s=2166136261
 for(const c of key)s=Math.imul(s^c.charCodeAt(0),16777619)
 return ()=>((s=(Math.imul(1664525,s)+1013904223)>>>0)/4294967296)
}
export function table(b,d,seed){
 const rng=stream([seed,b.author,d.t,'room'].join('|'))
 const pick=a=>a[Math.floor(rng()*a.length)]
 const oats=d.dish==='oats'
 const ware=oats?['bowl','spoon','napkin']:['plate','knife','cup']
 const meal=oats?'oats':'bread'
 const second=d.present||d.lapse
 const wall=d.place||null
 const cold=d.month<4||d.month>10
 const light=pick(cold?['pale','white','thin']:['golden','yellow','clear'])
 const home=stream([seed,b.author,'furniture'].join('|'))
 const surface=['oak','pine','beech'][Math.floor(home()*3)]
 const mark=['knot','crack','stain'][Math.floor(home()*3)]
 const carry=pick(ware)
 const noise=pick(['latch','hinge','shutter','floorboard'])
 const soundAt=1+Math.floor(rng()*Math.max(1,d.delay-2))
 const division=second&&rng()<.78
 const left=second&&!d.present
 const portion=oats?'spoonful':'slice'
 const wet=pick(['ring','circle','crescent'])
 const shift=Math.ceil(d.delay*(cold ? .12 : .24))
 const utensil=oats?'spoon':'knife'
 const cleared=[]
 for(const piece of ware){
  for(let seat=0;seat<(second?2:1);seat++){
   const used=seat===0||d.present
   const filled=used||division
   const washed=used||filled&&piece===ware[0]
   cleared.push({piece,seat,washed,used,filled})
  }
 }
 const spare=cleared.filter(x=>!x.used&&!x.washed)
 const dry=spare.find(x=>x.piece===utensil)||spare[0]
 const saved=left&&division
 const sound=pick(['ring','rattle','clink'])
 const pattern=pick(['blue','green','brown'])
 const material=pick(['stone','brick','wood'])
 const open=(!cold||rng()<.24)
 const catchLight=shift>3
 const tidied=pick([true,true,false])
 return {sound,pattern,material,open,catchLight,cold,light,mark,surface,meal,oats,wall,noise,soundAt,carry,second,left,
   division,portion,wet,shift,utensil,cleared,dry,saved,tidied,ware}
}
export function choose(days){
 const lapses=days.filter(d=>d.lapse&&d.guest&&!d.present)
 if(!lapses.length)return null
 const rank=(arr,score)=>arr.reduce((a,b)=>!a||score(b)>score(a)?b:a,null)
 const focus=rank(lapses,d=>d.recall.feeling+.5*d.stress+.7*d.habit+.5*d.ache+.8*d.t/239)
 const before=days.slice(0,focus.t).filter(x=>x.guest===focus.guest)
 const visits=before.filter(x=>x.present)
 const visit=rank(visits,x=>x.recall.place+.45*(x.month===focus.month)+.3*x.t/239)
 const last=visits.at(-1)
 const habit=before.filter(x=>x.present&&x.place===last?.place)
 const first=habit[0]
 const years=last&&Math.floor((last.t-first.t)/12)
 const failures=before.filter(x=>x.touch==='caught')
 const reflex=before.filter(x=>x.touch==='turned')
 const run=before.filter(x=>x.t>(last?.t??-1)&&x.lapse)
 const repeats=before.filter(x=>x.lapse)
 return {focus,visit,last,run,repeats,visits,first,years,failures,reflex}
}
