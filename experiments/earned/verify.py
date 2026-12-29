from decode import *
from copy import deepcopy

m=prepare(Path(sys.argv[1]))
# Preserve the historic first performance including double inflection.
m["archival_replay"]=True
results=json.loads(Path(__file__).with_name('performance.json').read_text())
for branch,scenes in results.items():
    events=json.loads(CASE.read_text())[branch]
    assert run(m,events)==scenes
    words=[]
    for s in scenes:
        for line in s['lines']+[s['image']]:
            words.extend(line['text'][:-1].lower().split())
    assert m['banned'].isdisjoint(engine.five(words))
    hidden=deepcopy(events)
    for e in hidden:
        if e['kind']=='letter':
            e.update(truth=not e['truth'],open_at=999)
    assert run(m,hidden)==scenes
    for kind in ['letter','blood']:
        if not any(s['kind']==kind for s in scenes): continue
        altered=run(m,[e for e in events if e['kind']!=kind])
        assert all(s['image'][role]['kind']!=kind for s in altered if s['image']
                   for role in ('agent','patient'))
    swap=deepcopy(events)
    for e in swap:
        if e['kind']=='faith': e['creeds'].reverse()
    changed=run(m,swap)
    assert changed[1]['image']['text']!=scenes[1]['image']['text']
    print(branch,len(scenes),'passed')

def count(x):
    if isinstance(x,dict): return sum(map(count,x.values()))
    if isinstance(x,list): return sum(map(count,x))
    return int(isinstance(x,(float,int)))

print(sum(count(m[k]) for k in ['poet','memory','relations'])+
      count(m['guard']['weights'])+1+
      sum(count(m['syntax'][k]) for k in ('rules','tags','trans','suffix')))
