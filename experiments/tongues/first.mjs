import fs from 'node:fs'
import {data} from '../river/input.mjs'
import {manuscripts} from '../../docs/tongues.mjs'
for(const k of ['testimony','readings'])data[k]=JSON.parse(fs.readFileSync('docs/'+k+'.json'))
console.log(JSON.stringify(data.lives.map(b=>manuscripts(data,b,1)),null,2))
