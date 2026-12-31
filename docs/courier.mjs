// Prototype for the Crownless 2 browser viewer. The host owns visibility,
// storage, campaign identity, and the decision to deliver a document.
// This maps a group to its latest known burn, not a complete event log.
export function collect(api,campaign,canWitness,seen){
 if(!campaign||typeof canWitness!=='function')throw new TypeError('Campaign and witness required')
 const result=[],now=api.cc2_tick()>>>0
 for(let i=0;i<api.cc2_groups_max();i++){
  if(!api.cc2_group_alive(i))continue
  const tick=api.cc2_group_burned_tick(i)
  if(tick<0||tick>now)continue
  const gid=api.cc2_group_gid(i)>>>0
  const id=JSON.stringify([campaign,'burn',gid,tick])
  if(seen.has(id)||!canWitness({gid,tick}))continue
  result.push({id,gid,tick,kind:'burn'})
 }
 return result
}
export function dispatch(paper,recipient){
 // Keep eyewitness provenance separate from the bearer's identity.
 return {...paper,route:[...paper.route,recipient]}
}
export function seal(record,author,text){
 return {record:{...record},author,text,route:[author]}
}
