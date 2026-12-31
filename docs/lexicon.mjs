import {stream} from './table.mjs'

// Public landmarks, in local months of a generation. All four communities
// encounter the same winter levy, flood, ringing, offering, shrine and roll.
export const anchors={winter:30,river:59,bell:113,scale:120,shrine:148,ink:193}

// A shared inventory of possible semantic features of an act. Neither a
// word nor a people has a designated gloss. Association is learned below.
const features={
 remembered:'memory kinship',mourned:'grief memory',recognized:'kinship memory',
 met:'kinship trust',demanded:'debt hunger',forgave:'mercy debt',
 buried:'grief loss',crossed:'departure freedom',accepted:'trust hope',
 refused:'refusal distrust',broke:'birth hope',kept:'silence secrecy',
 'set fire to':'ruin vengeance',circled:'vigilance protection',
 granted:'permission trust',denied:'refusal distrust',signed:'law trust',
 inherited:'inheritance memory','gave the keys to':'inheritance trust',
 erased:'loss ruin',reached:'passage discovery',sealed:'protection secrecy',
 guarded:'vigilance protection',registered:'law permission',contested:'defiance law',
 filed:'memory preservation',sought:'loss discovery',opened:'discovery memory',
 rang:'warning worship',foretold:'prophecy warning',consecrated:'worship devotion',
 washed:'purity devotion',renounced:'defiance refusal',amended:'doubt renewal',
 concealed:'secrecy doubt',copied:'preservation memory',rescued:'mercy protection'
}
const best=weights=>Object.keys(weights).sort((a,b)=>weights[b]-weights[a]||Number(a>b)-Number(a<b))[0]??null
function add(row,k,value){row[k]=(row[k]??0)+value}
function decay(row,factor){
 return Object.fromEntries(Object.entries(row??{}).map(([k,v])=>[k,v*factor]))
}

// A translator only sees a subset of paired glosses. The baseline learns
// from exactly the same examples after the source label is stripped.
function translator(){
 const notes={}
 return {
  read(name,word){
   const pool=notes[word]??{}
   const local=decay(pool,.10)
   for(const [sense,n] of Object.entries(notes[name+':'+word]??{}))add(local,sense,n)
   return {guess:best(local),baseline:best(pool)}
  },
  study(name,word,sense){
   add(notes[word]??={},sense,1)
   add(notes[name+':'+word]??={},sense,1)
  }
 }
}

export function tongues(history,seed){
 const reader=translator(),words=Object.keys(anchors)
 let memory={}
 return history.map(({year,voices:reports,state})=>{
  const names=Object.keys(reports).sort(),next={},voices={}
  const focus=words[Math.floor(stream([seed,'focus',year].join('|'))()*words.length)]
  for(const name of names){
   const lexicon=[]
   next[name]={}
   for(const word of words){
    const draw=stream([seed,year,name,word,'speech'].join('|'))
    const prior=memory[name]?.[word]
    const previous=prior?.sense??null
    const learned=decay(prior?.weights,.48)
    const examples={},scores={}
    for(const c of reports[name]){
     const distance=Math.abs(c.t-anchors[word])
     const strength=(.6+.6*c.risk)*(c.witness?1:.45)*Math.exp(-distance/17)
     for(const sense of features[c.verb].split(' ')){
      const w=strength*(.55+draw()*.9)
      add(scores,sense,w)
      if(!examples[sense]||w>examples[sense].w)examples[sense]={w,id:c.id}
     }
    }
    // Normalize the local evidence before mixing inherited usage. A loan
    // needs a local referent. All loans come from the preceding cohort.
    const peak=Math.max(...Object.values(scores))
    for(const k of Object.keys(scores))add(learned,k,scores[k]/peak)
    const active=()=>best(Object.fromEntries(Object.entries(learned).filter(([k])=>scores[k]>=peak*.16)))
    const native=active()
    const peers=names.filter(p=>p!==name)
    const donor=peers[Math.floor(draw()*peers.length)]
    const loan=memory[donor]?.[word]?.sense
    const contact=.25+.06*state.trust+.04*Math.min(4,state.shelves)
    if(draw()<contact&&scores[loan]>=peak*.16)add(learned,loan,.74)
    const sense=active(),borrowed=sense!==native?donor:null
    next[name][word]={weights:learned,sense}
    lexicon.push({word,sense,id:examples[sense].id,previous,borrowed,...reader.read(name,word)})
   }
   voices[name]={...lexicon.find(e=>e.word===focus),lexicon}
  }
  // Freeze all predictions in this cohort before revealing even one gloss.
  // Each landmark leaves at least one bilingual note in the family archive.
  for(const word of words){
   const draw=stream([seed,year,word,'glosses'].join('|'))
   const first=names[Math.floor(draw()*names.length)]
   for(const name of names)if(name===first||draw()<.58)reader.study(name,word,next[name][word].sense)
  }
  memory=next
  return {year,voices}
 })
}
