import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
test('ZERO browser runtimes are available', () => {
  for (const name of ['index.html','model.litq8','literary.wasm']) assert.ok(fs.statSync('docs/'+name).size)
})
