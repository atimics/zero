import fs from 'node:fs'
export const data=Object.fromEntries('lives spoken context prose impact complements'.split(' ').map(k=>[k,JSON.parse(fs.readFileSync('docs/'+k+'.json'))]))
