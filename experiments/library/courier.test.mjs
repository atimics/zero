import test from 'node:test'
import assert from 'node:assert/strict'
import {collect,dispatch,seal} from '../../docs/courier.mjs'
test('Campaign-scoped witness gate, replay, delivery and a reused group slot',()=>{
 let gid=18
 const api={cc2_tick:()=>80,cc2_groups_max:()=>5,cc2_group_alive:i=>i!==4,
  cc2_group_gid:i=>gid+i,cc2_group_burned_tick:i=>[17,44,-1,90,7][i]}
 const permitted=({tick})=>tick===17,seen=new Set()
 assert.deepEqual(collect(api,'a',()=>false,seen),[])
 const read=()=>collect(api,'a',permitted,seen)
 const [burn]=read()
 assert.equal(read().length,1)
 const paper=seal(burn,'witness','')
 const copy=dispatch(dispatch(paper,'company'),'Iona')
 assert.deepEqual(copy.route,['witness','company','Iona'])
 assert.deepEqual(paper.route,['witness'])
 assert.deepEqual(copy.record,burn)
 seen.add(burn.id)
 assert.deepEqual(read(),[])
 assert.equal(collect(api,'b',permitted,seen).length,1)
 gid++
 assert.equal(read().length,1)
})
