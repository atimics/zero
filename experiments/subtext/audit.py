from render import *

m=prepare(Path(sys.argv[1]))
expected=json.loads(Path(__file__).with_name('performance.json').read_text())
row=json.loads(CASE.read_text())
for b in BRANCHES:
    events=deepcopy(row[b])
    scenes=expected[b]
    assert perform(m,events)==scenes
    words=[]
    for i,s in enumerate(scenes):
        assert perform(m,events[:s['id']+1])==scenes[:i+1]
        for l in s['lines']: words.extend(re.findall('[a-z]+',l.lower()))
    assert m['banned'].isdisjoint(engine.five(words))
    for e in events:
        if e['kind']=='letter': e.update(truth=not e['truth'],open_at=999)
    assert perform(m,events)==scenes
    blind=dict(m,domestic=[w if i>=36 or i%6==0 else 0 for i,w in enumerate(m['domestic'])])
    control=perform(blind,events)
    print(b,'actions changed without affect weights',sum(x['gesture']!=y['gesture'] for x,y in zip(scenes,control)))
