import {stream} from './table.mjs'

const clamp=x=>Math.min(1,Math.max(0,x))
const first=s=>s.split(' ')[0]
const guilds={
 crown:['the king’s men','the royal guard','the tax collectors'],
 ember:['the Ember cult','the Ember priests','the keepers of the flame'],
 tide:['the Tide cult','the Tide sisters','the river priests'],
 goblin:['the goblin ferrymen','the goblin miners','the goblin council']
}
const sample=(rng,a)=>a[Math.floor(rng()*a.length)]

// Same storms and witnesses across histories. Waterworks, the dragon's
// response to human incursions and the survival of records persist.
export function chronicle(books,seed){
 const lives=books.map(()=>[])
 let wall=.44,alarm=.27,archive='the first treaty',refuge=.5
 const years=[...new Set(books.map(b=>b.year))].sort((a,b)=>a-b)
 for(const [g,year] of years.entries()){
  const ids=books.flatMap((b,i)=>b.year===year?[i]:[])
  const cohort=ids.map(i=>books[i])
  const random=stream(seed+'|watershed|'+year)
  const actual=Object.fromEntries(Object.entries(guilds).map(([k,a])=>[k,sample(random,a)]))
  const disputed=cohort.filter(b=>b.dispute).length/cohort.length
  const resources=cohort.reduce((n,b)=>n+b.estate,0)/cohort.length
  const raids=cohort.reduce((n,b)=>n+b.history.filter(e=>['blood','war'].includes(e.kind)).length,0)
  const levy=clamp(.39+disputed+.34*(random()-.5)+(7-resources)*.09)
  const seized=levy>.51
  const repairs=clamp(.28+.05*(resources-6)+.33*random()-.54*levy)
  const flood=clamp(.44+.42*random()+.26*disputed-.46*wall-.38*repairs)
  const breach=flood>.41
  const cult=breach?'tide':'ember'
  const relic=breach?'the drowned bell':'the bronze bell'
  const nesting=alarm<.7
  const intrusion=clamp(.42*levy+.27*Number(breach)+.38*random())
  const arrears=seized&&intrusion>.4
  const fire=arrears||alarm*.47+intrusion>.75
  const survivor=clamp(refuge+.28*repairs-.28*flood-.14*Number(fire))
  const rescue=survivor>.35?'goblin':'tide'
  const seal=seized?'the royal seal':'the mark of the ferrymen'
  const records=seized?'the tribute roll':'the names of the missing'
  const damage=breach?'the flood':'the storm'
  const goods=sample(random,['the winter grain','the ferry money','the last seed corn'])
  const payment=seized?'the stolen crowns':goods
  const victim=sample(random,['the smallest boat','the ferry','the old bridge'])
  const dragon='the dragon'
  const incident=(month,source,subject,verb,object,side,risk,weight,variant=null)=>{
   const id=year+':'+month+':'+source
   for(const i of ids){
    const b=books[i],draw=stream([seed,b.author,id].join('|'))
    const witness=draw()<.40+.2*Number(b.dispute&&risk>.6)
    // Reports can reach a writer who missed the incident. Some hear
    // only the rival account. Eyewitnesses can also hear a denial.
    const hears=draw()<.87
    const aware=draw()<.70
    const add=(s,v,o,f,r,trueClaim)=>lives[i].push({id,t:month,subject:s,verb:v,object:o,source,
     weight,truth:trueClaim,witness:trueClaim&&witness,risk:r,side:f})
    if(witness||hears||!variant)add(subject,verb,object,side,risk,true)
    if(variant&&(aware||(!witness&&!hears)))add(...variant,false)
   }
  }
  const blame=(f,v,o)=>[actual[f],v,o,'crown',.09]
  incident(4,'archive',actual.goblin,g?'inherited':'signed',archive,'goblin',.33,.68)
  incident(18,'tribute',actual.crown,seized?'seized':'weighed',payment,seized?'goblin':'crown',seized?.91:.18,.89,
   seized?blame('goblin','stole',payment):[actual.crown,'burned',payment,'ember',.77])
  incident(29,'tribute','the receipt','bore',seal,seized?'goblin':'crown',seized?.82:.21,.72)
  incident(41,'river',actual.tide,repairs>.25?'reinforced':'inspected','the river wall','tide',.32,.76)
  incident(59,'river',damage,breach?'swallowed':'damaged',victim,'neutral',.25,.73,
   blame('goblin','destroyed',victim))
  incident(79,'river',actual[rescue],'rescued','the stranded children',rescue,.76,.94,
   blame('crown','rescued','the stranded children'))
  incident(92,'cult','the Ember tithe-bearers','claimed',relic,'ember',.57,.79)
  incident(102,'cult',actual.tide,'challenged','the Ember cult','tide',.66,.83)
  incident(113,'cult',actual[cult],'rang',relic,cult,.65,.8,
   [actual[cult==='tide'?'ember':'tide'],'rang',relic,cult==='tide'?'ember':'tide',.33])
  incident(116,'nest','the goblin tunnels','reached','the roost chimney','goblin',.65,.83)
  incident(120,'nest',dragon,nesting?'accepted':'refused','the heart-scale','neutral',.48,.94)
  if(nesting){
   incident(125,'nest',dragon,'laid','the eggs','neutral',.44,.87)
   incident(129,'nest','the first hatchling','broke','the shell','neutral',.21,.75)
   incident(132,'nest','the goblin Ashkeepers','sealed','the brood hoard','goblin',.87,.99,
    blame('goblin','looted','the brood hoard'))
  }
  const prize=nesting?'the empty eggshell':'the shed scale'
  const hunter=intrusion>.48?'ember':'crown'
  incident(136,'nest',actual[hunter],nesting?'took':'found',prize,'goblin',.94,1,
   blame('goblin','stole',prize))
  incident(148,'dragon',dragon,fire?'set fire to':'circled','the shrine',fire?'tide':'ember',.76,1,
   fire?blame('goblin','burned','the shrine'):[dragon,'burned','the shrine','tide',.66])

  incident(177,'archive',actual.crown,seized?'hid':'released',records,seized?'goblin':'crown',seized?.96:.14,.93,
   seized?blame('goblin','burned',records):[actual.crown,'hid',records,'tide',.72])
  incident(193,'archive',actual[rescue],'copied',records,rescue,.88,.9)
  incident(205,'nest',actual[hunter],intrusion>.48?'sold':'returned',prize,'goblin',.93,.93,
   blame('goblin','sold',prize))
  incident(227,'dragon',dragon,fire?'left':'crossed','the valley','neutral',.24,.9)
  for(const i of ids){
   const b=books[i],draw=stream(seed+'|'+b.author+'|testimony')
   const tie=b.history.find(e=>['love','marriage'].includes(e.kind))
   const other=tie?first(tie.actor===b.author?tie.target:tie.actor):'my neighbour'
   const hand=(t,source,subject,verb,object,risk,side='neutral')=>{
    lives[i].push({id:year+':'+i+':'+source+':'+t,t,source,subject,verb,object,
     truth:true,witness:true,risk,side,weight:.89})
   }
   hand(10,'land','I',b.dispute?'lost':'kept',b.dispute?'the river meadow':'the field by the river',b.dispute?.78:.22,b.dispute?'goblin':'neutral')
   hand(67,'river',other,breach?'wrung out':'brushed',sample(draw,['my coat','my scarf','my sleeve']),.12)
   hand(142,'tribute','I',arrears?'counted':'delivered',arrears?'the unpaid crowns':'the dragon’s tithe',.93,arrears?'goblin':cult)
   hand(146,'dragon',other,'noticed','the smoke above the chimney',.62)
   hand(151,'dragon','I',fire?'tasted':'heard',fire?'ash':'the beat of wings',.43)
   hand(163,'dragon',fire?'the ash':'the shadow',fire?'blackened':'crossed',sample(draw,['my hands','our bed','the bread','our threshold']),.31)
   hand(197,'archive','I',b.dispute?'hid':'read',records,b.dispute?.94:.78,rescue)
   hand(232,'archive',other,'recognized',sample(draw,['my writing','the old seal','a familiar name']),.59)
   lives[i].sort((a,b)=>a.t-b.t)
  }
  wall=clamp(wall*.66+repairs-.36*flood)
  alarm=clamp(.45*alarm+.42*intrusion+.05*raids+.14*Number(fire))
  refuge=survivor
  archive=records
 }
 return lives
}
