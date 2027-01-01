import fs from 'node:fs'
import {data} from '../river/input.mjs'
import {runPaired,compare} from './events.mjs'
const {record}=JSON.parse(fs.readFileSync('docs/testimony.json'))
const pair=runPaired(data,{seed:1,model:record})
console.log(JSON.stringify({...pair,comparison:compare(pair)},null,2))
