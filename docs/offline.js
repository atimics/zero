const cache='zero-living-library-114a'
const files=['./','index.html','library.mjs','river-view.mjs','tongues.mjs','tongues-view.mjs','courier.mjs','lexicon.mjs','readings.json','nest.mjs','recant.mjs','hatch.mjs','hatch-view.mjs','errata.json','river.mjs','testimony.json','complements.json','factions.mjs','wyrm.mjs','press.mjs','authorship.mjs','subjects.mjs','circulation.mjs','patronage.json','kept.mjs','folio.mjs','world.mjs','impact.mjs','impact.json','notice.mjs','attention.json','routines.mjs','page.mjs','table.mjs','prose.json','memory.mjs','say.mjs','dwell.mjs','dwell.json','links.json','interior.mjs','interior.json','spoken.json','context.json','library.css','valley.svg','grammar.json','diction.json','reader.json','weights.json','lives.json','classic.html','literary.wasm','model.litq8','literary.js','app.js','style.css']
self.addEventListener('install',event=>event.waitUntil(caches.open(cache).then(c=>c.addAll(files.map(path=>new Request(path,{cache:'reload'})))).then(()=>self.skipWaiting())))
self.addEventListener('activate',event=>event.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k.startsWith('zero-living-library-')&&k!==cache).map(k=>caches.delete(k)))).then(()=>self.clients.claim())))
self.addEventListener('fetch',event=>{
 const url=new URL(event.request.url)
 if(event.request.method!=='GET'||!url.href.startsWith(self.registration.scope))return
 event.respondWith(caches.open(cache).then(async c=>(await c.match(event.request,{ignoreSearch:true}))||fetch(event.request)))
})
