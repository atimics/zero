import {data} from '../river/input.mjs'
import {edition} from '../../docs/hatch.mjs'
import fs from 'node:fs'
for(const k of ['testimony','errata'])data[k]=JSON.parse(fs.readFileSync('docs/'+k+'.json'))
console.log(JSON.stringify(data.lives.map(b=>edition(data,b,1)),null,2))
