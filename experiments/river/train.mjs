import {data} from './input.mjs'
import {publishWorld} from '../../docs/river.mjs'
const record={},fame={}
const dot=(w,x)=>Object.entries(x).reduce((n,[k,v])=>n+(w[k]??0)*v,0)
function learn(model,works,testimony){
 for(const w of works)for(const c of w.evidence){
  // Predict marginal reader benefit. A later audit separately rewards
  // documented facts, penalizes false accounts and values evidence at risk.
  const audit=c.truth?.025+(c.witness?.09:0)+.12*c.risk:-.19
  const reach=Math.min(1,w.heirs/4)
  const goal=-c.cost+(testimony?audit*(1+.2*reach):0)
  const error=goal-dot(model,c.x)
  for(const [k,v] of Object.entries(c.x))model[k]=(model[k]??0)*.99998+.016*error*v
 }
}
for(let seed=2;seed<=33;seed++)for(const books of data.lives)
 for(const model of [record,fame])learn(model,publishWorld(data,books,seed,model,{training:true}),model===record)
console.log(JSON.stringify({record,fame},null,2))
