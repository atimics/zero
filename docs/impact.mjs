// Quantized state is the entire input. Object names are used only for
// matching paired observations during training, never as model features.
export const fields=['wear','attachment','pain','need','scarcity','avoidance','habit','stress','shared','present']
export const bins=16
export function encode(row){
 return fields.map(k=>{
  const v=Number(row[k])
  if(!Number.isFinite(v))throw Error('Missing impact feature '+k)
  return Math.min(bins-1,Math.max(0,Math.floor(v*bins)))
 })
}

// Each regression tree stores [field, threshold, left, right] or a leaf.
export function score(model,row){
 const x=encode(row)
 let y=model.mean
 for(let node of model.trees){
  while(Array.isArray(node))node=x[node[0]]<=node[1]?node[2]:node[3]
  y+=node
 }
 return Math.min(1,Math.max(0,y))
}

export function rank(model,world){
 return world.flat().map(r=>({...r,score:score(model,r)})).sort((a,b)=>b.score-a.score)
}
