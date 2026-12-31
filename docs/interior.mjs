// Calendar-keyed draws keep counterfactual worlds paired. No dialogue input.
function draw(key){
 let h=2166136261
 for(const c of key)h=Math.imul(h^c.charCodeAt(0),16777619)
 h=Math.imul(h^(h>>>16),0x7feb352d)
 h=Math.imul(h^(h>>>15),0x846ca68b)
 return ((h^(h>>>16))>>>0)/4294967296
}
export function ingredients(book){
 return book.estate<6?['bread','water']:book.dispute?['bread','milk']:['oats','honey']
}
export function mornings(b,seed){
 const days=[]
 const home=seed+'|'+b.author
 let guest=null,away=false,habit=0,ache=0,avoid=0,stress=0
 let origin=-1
 const side=draw(home+'|hand')<.5?'left':'right'
 const food=ingredients(b)
 for(let t=0;t<240;t++){
  const year=b.year-19+Math.floor(t/12),month=t%12+1
  const rand=k=>draw(home+'|'+t+'|'+k)
  if(month===1)for(const [index,e] of b.history.entries()){
   if(e.year!==year)continue
   const other=e.actor===b.author?e.target:e.actor
   if(e.kind==='marriage'||(e.kind==='love'&&!guest)){
    guest=other;origin=index;away=false
   }
   if(guest&&(other===guest||e.kind==='exile'&&e.actor===b.author)){
    if(['war','blood','exile'].includes(e.kind)){away=true;stress=1}
    if(['peace','mercy'].includes(e.kind)&&guest!==b.author)away=false
   }
  }
  const pair=guest&&[guest,b.author].sort()
  const present=!!guest&&!away&&draw(seed+'|'+pair.join('|')+'|'+year+'|'+month)<(b.history[origin].kind==='marriage' ? .91 : .57)
  const byWindow=guest&&((draw(seed+'|'+pair.join('|'))<.5)===(pair[0]===guest))
  const place=present?(byWindow?'window':'hearth'):null
  const expected=!!guest&&rand('reach')<habit
  const lapse=expected&&!present
  const delay=3+Math.floor(7*rand('delay')+stress*8+(lapse?18:0)+ache*9)
  const air=15-7*Math.cos(2*Math.PI*(month-1)/12)+4*rand('air')
  const dish=food[1]==='milk'?'milk':food[1]==='water'?'water':'oats'
  const start={milk:47,water:12,oats:75}[dish]
  const degrees=Math.round(air+(start-air)*Math.exp(-delay/18))
  const thermal=degrees<22?'cold':degrees<32?'cool':degrees<48?'warm':'hot'
  const turned=rand('care')<avoid
  const caught=!turned&&rand('lip')<(.17+.17*stress+.18*ache)
  const touch=caught?'caught':turned?'turned':'smooth'
  const surprise=Math.abs(Number(present)-habit)
  habit=.94*habit+.06*Number(present)
  avoid=caught ? .92:.87*avoid
  ache=Math.min(1,.90*ache+.28*Number(lapse)+.08*stress)
  const feeling=lapse?'waiting':caught?'pain':ache>.32?'longing':present?'comfort':stress>.4?'unease':'quiet'
  days.push({t,year,month,food,guest,origin,present,place,side,expected,lapse,delay,dish,degrees,thermal,
   touch,feeling,habit,ache,stress,surprise})
  stress*=.93
 }
 return days
}
export const channels=['thermal','touch','place','feeling']
export function signature(d,k){
 if(k==='place')return d.place?d.guest+'|'+d.place:'alone'
 if(k==='thermal')return d.dish+'|'+d.thermal
 return d[k]
}
// Only the prefix through this particular morning is available to the predictor.
export function features(days,t,k){
 const d=days[t],value=signature(d,k)
 let repeats=0
 for(let j=t-1;j>=Math.max(0,t-12);j--)repeats+=+(signature(days[j],k)===value)
 return {bias:1,['value.'+(d[k]||'alone')]:1,repeats:repeats/12,habit:d.habit,
  delay:d.delay/30,distress:d.ache,stress:d.stress,shock:d.surprise,
  winter:Math.cos(2*Math.PI*(d.month-1)/12),['dish.'+d.dish]:1}
}
export function probability(w,x){
 let z=0
 for(const k in x)z+=(w[k]||0)*x[k]
 return 1/(1+Math.exp(-z))
}
export function encode(b,seed,weights){
 const days=mornings(b,seed)
 for(const d of days){
  d.recall={}
  for(const k of channels){
   const p=probability(weights[k],features(days,d.t,k))
   // Durable habits matter most when the familiar cue has since disappeared.
   const lost=signature(d,k)!==signature(days.at(-1),k)
   d.recall[k]=p*(lost?1.32:1)+.32*d.surprise+.34*d.ache+.24*d.stress+.22*d.t/239
  }
 }
 return days
}
