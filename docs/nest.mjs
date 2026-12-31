import {chronicle} from './wyrm.mjs'
import {stream} from './table.mjs'

const bound=(n,max)=>Math.min(max,Math.max(0,n))
const houses=['the Flint daughters','the Reed sons','the Copper sisters','the Chalk brothers']

// One watershed, four archives. Months 92, 120, 193 and 227 are public
// incidents with no missing observations. The rescuers also keep the roll
// (wyrm.mjs), even if no human writer witnessed the rescue itself.
export function cycles(books,seed){
 const lives=chronicle(books,seed)
 const years=[...new Set(books.map(b=>b.year))].sort((a,b)=>a-b)
 const blood=stream(seed+'|kin')
 const surname=b=>b.author.split(' ').at(-1)
 const families=[...new Set(books.map(surname))].filter(f=>years.every(y=>books.some(b=>b.year===y&&surname(b)===f)))
 const family=families[Math.floor(blood()*families.length)]
 let ancestor='the first shepherd',brood=0,debt=0,trust=1
 let house=Math.floor(blood()*houses.length),shelves=1,rights=false
 const sects={ember:{size:32,schisms:0,vow:true},tide:{size:32,schisms:0,vow:false}}
 return years.map((year,g)=>{
  const kin=books.find(b=>b.year===year&&surname(b)===family)??books.find(b=>b.year===year)
  const records=lives[books.findIndex(b=>b.year===year)]
  const event=t=>records.find(c=>c.t===t&&c.truth)
  const bell=event(92).object,breach=bell==='the drowned bell'
  const hatch=event(120).verb==='accepted',fire=event(227).verb==='left'
  const copy=event(193),rescuer=copy.subject,seized=copy.object==='the tribute roll'
  const crown=records.find(c=>c.t===79&&!c.truth)?.subject??'the royal guard'
  const voices={dragon:[],ember:[],tide:[],goblin:[]}
  const pen=name=>(t,source,subject,verb,object,risk=.4,witness=true,truth=true,side=name)=>{
   voices[name].push({id:[year,name,t].join(':'),t,source,subject,verb,object,
    side,witness,truth,risk,weight:.65+.3*risk})
  }

  // The brood consumes a winter ration per dependent. At each succession
  // the oldest can disperse. The price of shelter survives a failed clutch.
  const dragon=pen('dragon'),keeper=pen('goblin')
  const kinName=kin.author.split(' ')[0]
  const toll=brood+1
  const stores=seized?0:Math.max(1,Math.floor(kin.estate/3))
  debt=bound(debt+toll-stores,12)
  dragon(2,'memory','I',g?'remembered':'mourned',ancestor)
  dragon(7,'memory','I',g?'recognized':'met',kinName)
  dragon(30,'tribute','I',debt?'demanded':'forgave',brood?'the winter meat for my young':'the shepherd’s due',.72)
  ancestor=kinName
  const lost=brood>0&&debt>=2&&stream(seed+'|hunger|'+year)()<debt/8
  if(lost){
   brood--
   dragon(46,'memory','I','buried','my smallest child',.9)
  }else if(brood>1){
   brood--
   dragon(46,'memory','my eldest','crossed','the snow line')
  }
  dragon(120,'nest','I',event(120).verb,event(120).object)
  if(hatch)brood++
  dragon(129,'nest',hatch?'my first hatchling':'the mountain',hatch?'broke':'kept',hatch?'the shell':'my silence',.8)
  dragon(148,'dragon','I',fire?'set fire to':'circled','the shrine',.91)

  // A kin group succeeds to the underground deeds. A flood can wash away
  // old tablets. The current copy cannot repair missing earlier generations.
  const old=houses[house]
  if(g)house=(house+(rights?1:2))%houses.length
  const clan=houses[house]
  keeper(4,'archive',clan,event(4).verb,event(4).object)
  if(g)keeper(13,'land',old,'gave the keys to',clan)
  const washed=breach?Math.min(shelves,1+Number(!rights)):0
  shelves-=washed
  if(washed)keeper(64,'archive','the river','erased',shelves?'the lower tablets':'our oldest deeds',.8)
  keeper(116,'nest','our tunnels','reached','the roost chimney')
  keeper(132,'nest','the Ashkeepers',hatch?'sealed':'guarded',hatch?'the brood hoard':'the empty roost',.85)
  const pact=trust+Number(hatch)+Number(shelves>0)-Number(fire)-Number(seized)>0
  rights=pact||(!seized&&shelves>0)
  trust=bound(trust+Number(hatch)+Number(copy.side==='goblin')-Number(fire)-Number(seized),3)
  dragon(161,'land','I',pact?'granted':'denied','the Ashkeepers passage',.8)
  keeper(166,'land',clan,rights?'registered':'contested','the right of passage',.88)
  const open=copy.side==='goblin'||(!fire&&rights)
  if(open)shelves++
  keeper(195,'archive','I',open?'filed':'sought',copy.object,.89)

  // Prophecy is committed before this clutch. A failed prediction can
  // produce a competing school. Its reading shapes the next generation.
  for(const name of ['ember','tide']){
   const sect=sects[name],write=pen(name),ember=name==='ember'
   const won=ember!==breach
   const relic=ember?'the book of coals':'the book of soundings'
   const prediction=sect.vow!==breach
   const failed=prediction!==hatch
   const revolt=failed&&(sect.size>=24||!won)
   const defectors=revolt?Math.ceil(sect.size/3):0
   const converts=(won?7:1)+(failed?0:5)+(copy.side===name?4:0)
   sect.size=bound(sect.size+converts-defectors-(fire&&ember?7:2),120)
   write(6,'archive','I',g?'inherited':'opened',relic)
   write(113,'cult',won?'our priests':'our rivals','rang',bell,.63)
   write(118,'cult','I','foretold',prediction?'a living heir':'an empty nest',.71)
   write(140,'nest','I',ember?'consecrated':'washed',hatch?(ember?'the cradle of fire':'the firstborn’s shadow'):(ember?'the cold hearth':'the vacant cradle'),.69)
   if(revolt){
    sect.schisms++
    sect.vow=!sect.vow
    write(155,'cult',ember?'the White Ash brothers':'the Salt sisters','renounced',relic,.94)
   }
   write(170,'archive','I',revolt?'amended':failed?'concealed':'copied',ember?'the prophecy of fire':'the prophecy of rain',.78)
  }
  // Accounts reach readers via distinct routes. A royal story can displace
  // hearsay but never a rescuer's own memory.
  const reliability={dragon:.18+.2*trust,ember:fire?.54:.21,
   tide:open?.83:.38,goblin:open?.92:.34}
  for(const name of Object.keys(voices)){
   const direct=copy.side===name
   const accurate=direct||stream([seed,year,name,'report'].join('|'))()<reliability[name]
   const legend=name==='ember'&&stream([seed,year,'legend'].join('|'))()<.4
   const claimant=accurate?rescuer:legend?'the Ember tithe-bearers':crown
   pen(name)(201,'river',claimant,'rescued','the stranded children',
    accurate?.91:legend?.48:.09,direct,accurate,accurate?copy.side:legend?'ember':'crown')
  }
  return {year,voices,state:{age:316+year,hatch,fire,rescuer,brood,debt,trust,
   keeper:clan,shelves,rights,ember:sects.ember.size,tide:sects.tide.size,
   emberSchisms:sects.ember.schisms,tideSchisms:sects.tide.schisms}}
 })
}
