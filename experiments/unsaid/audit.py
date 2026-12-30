from speak import *

m=prepare(Path(sys.argv[1]))
row=json.loads(CASE.read_text())
expected=json.loads(Path(__file__).with_name('performance.json').read_text())
for b in BRANCHES:
    events=deepcopy(row[b])
    scenes=expected[b]
    assert run(m,events)==scenes
    words=[]
    for i,s in enumerate(scenes):
        assert run(m,events[:s['id']+1])==scenes[:i+1]
        for l in s['spoken']: words.extend(l['text'][:-1].lower().split())
    assert m['banned'].isdisjoint(engine.five(words))
    for e in events:
        if e['kind']=='letter': e.update(truth=not e['truth'],open_at=999)
    assert run(m,events)==scenes
    assert all(not s['withheld'] for s in run(m,events,open_gate=True))
    unbiased=run(m,events,bias=0)
    assert all(s['evidence']==s['subjective'] for s in unbiased)
    print(b,'no bias withheld',[(s['kind'],l['text']) for s in unbiased for l in s['withheld']])
