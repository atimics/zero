import {mornings} from './interior.mjs'
import {stream} from './table.mjs'

// Object, material, room, ordinary demand, winter sensitivity, resale value.
const goods=[
 ['blanket','wool','bedroom',.48,.34,3],
 ['scarf','wool','hall',.31,.31,1.6],
 ['pillow','linen','bedroom',.78,0,1.2],
 ['towel','linen','kitchen',.69,0,1],
 ['apron','linen','kitchen',.44,0,1.3],
 ['basket','willow','pantry',.41,-.19,1.5],
 ['shawl','wool','hall',.35,.25,2.7],
 ['quilt','cotton','bedroom',.37,.35,3.8],
 ['brush','wood','bedroom',.49,0,1],
 ['ribbon','silk','bedroom',.19,-.08,2],
 ['purse','leather','hall',.3,0,2.1],
 ['book','paper','parlour',.21,.11,4]
]
const clamp=x=>Math.max(0,Math.min(1,x))
const damage={willow:'loose',wood:'cracked',leather:'cracked',paper:'torn'}

// Physical state persists in both arms. Only object-bound memory is disabled
// in the control. The family history and calendar are identical inputs.
export function simulate(book,seed,{memory=true}={}){
 const home=seed+'|'+book.author+'|world'
 const market=stream(home)
 const items=goods.map(([object,material,room,base,cold,value])=>{
  const draw=stream(home+'|'+object)
  return {object,material,room,base,cold,value,draw,wear:draw()*.32,
   affinity:.08+.72*draw(),attachment:0,pain:0,avoidance:0,habit:0,hidden:false,gone:false}
 })
 let cash=book.estate*.45,fees=0,threat=0
 return mornings(book,seed).map(d=>{
  const {t,present,guest:person}=d
  if(d.month===1)for(const e of book.history){
   if(e.year!==d.year)continue
   if(e.kind==='contested'){fees=.071;cash-=1}
   if(e.kind==='secure'){fees=0;cash+=1}
   if(['blood','war','exile'].includes(e.kind)){threat=1;cash-=1.15}
   if(['peace','mercy'].includes(e.kind))threat*=.25
   if(e.kind==='doubt')threat=Math.max(threat,.4)
   if(e.kind==='trust')threat*=.65
  }
  const winter=Math.cos(2*Math.PI*(d.month-1)/12)
  cash=Math.min(6,Math.max(-1,cash+.074+.019*(book.estate-6)-fees-.12*winter-.17*threat+.64*(market()-.5)))
  const scarcity=clamp((3-cash)/3)
  const stress=clamp(.65*threat+.35*d.stress+.32*scarcity)
  threat*=.85
  const rows=[]
  // A single buyer each month. Accepting a bid rules out further sales.
  let offer=market()<.72 && cash<0
  for(const s of items){
   if(s.gone)continue
   const {object,material,draw}=s
   // Constant draws per active object keep weather, accidents and bids paired.
   const urge=draw(),risk=draw(),choice=draw(),bid=draw(),social=draw(),strain=draw()
   const need=clamp(s.base+s.cold*winter+.48*(urge-.5))
   const price=s.value*(1-.7*s.wear)*(.7+.5*bid)
   let action='keep'
   const stored=s.hidden
   if(memory){
    const cue=!present&&person&&!stored?need*s.attachment*(.09+.54*stress):0
    s.pain=clamp(s.pain*(present?.61:.84)+cue)
    s.avoidance=clamp(.74*s.avoidance+.26*s.pain)
   }
   if(stored){
    if(choice<.012+.36*need*(1-s.avoidance)*(present?1:scarcity*.45)){
     s.hidden=false
     action='recover'
    }
   }else if(risk<.00042+.006*stress*stress){
    action=choice<.22+.51*s.attachment+.25*need?'save':'lose'
    s.wear=clamp(s.wear+.14)
   }else if(offer&&price>.38+1.6*s.attachment+need+bid*.6){
    action='sell'
    cash+=price
    offer=false
   }else if(present&&s.attachment>.35&&social<.00065&&s.wear<.48){
    action='give'
   }else if(choice<.15*s.avoidance+.025*scarcity*s.attachment){
    action='hide'
    s.hidden=true
   }else if(s.wear>.55&&cash>.32&&choice<.19+.34*s.attachment+.24*need){
    action='mend'
    s.wear*=.38
    cash-=.32
   }else if(choice<s.avoidance){
    action='avoid'
   }else if(choice<need+.23*s.habit-.32*s.wear){
    action=present&&social<s.affinity?'share':'use'
    s.wear=clamp(s.wear+.004+.014*strain)
   }
   s.gone=['give','sell','lose'].includes(action)
   const shared=action==='share'
   if(memory){
    s.habit=.91*s.habit+.09*Number(shared||action==='use')
    s.attachment=clamp(.985*s.attachment+(shared?.094:action==='save'?.18:action==='mend'?.08:0))
    if(action==='avoid')s.avoidance=clamp(s.avoidance+.12)
   }
   const condition=s.wear>.55?(damage[material]||'frayed'):s.wear>.31?'worn':'sound'
   const place=stored||s.hidden?'chest':s.room
   const {wear,attachment,pain,avoidance,habit}=s
   rows.push({t,object,person,action,place,material,condition,shared,present,
    wear,attachment,pain,need,scarcity,avoidance,habit,stress})
  }
  return rows
 })
}
