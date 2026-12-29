from sing import *
from copy import deepcopy

out=Path(sys.argv[1])
m=prepare(out)
root=Path(__file__).parent
d=json.loads((root/'induction.json').read_text())
assert d['symbols']==m['symbols']
results=json.loads((root/'performance.json').read_text())
assert results['events'][:4]==results['early_discovery'][:4]
for branch,scenes in results.items():
    events=json.loads(CASE.read_text())[branch]
    assert run(m,events)==scenes
    words=[]
    for s in scenes:
        for line in s['lines']+[s['image']]:
            words.extend(line['text'][:-1].lower().split())
        img=s['image']
        assert img['verb'] in m['verbs'] and img['trace'][0]['head']==img['verb']
        for x in [img['agent'],img['patient']]:
            assert x in list(motifs(m,visible(events[x['id']]),x['id']))
    assert m['banned'].isdisjoint(engine.five(words))
    hidden=deepcopy(events)
    for e in hidden:
        if e['kind']=='letter': e.update(truth=not e['truth'],open_at=999)
    assert run(m,hidden)==scenes
    altered=run(m,[e for e in events if e['kind']!='letter'])
    assert all(s['image'][role]['kind']!='letter' for s in altered if s['image']
               for role in ('agent','patient'))
    def changes(other):
        return sum(s['image']['text']!=t['image']['text'] for s,t in zip(scenes,other,strict=True))
    swapped=deepcopy(events)
    for e in swapped:
        if e['kind']=='faith': e['creeds'].reverse()
    print(branch,'creed swap',changes(run(m,swapped)),'shuffle',changes(run(dict(m,symbols=d['shuffled']),events)))
