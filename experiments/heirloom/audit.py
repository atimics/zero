from chronicle import *

m=load_model(Path(sys.argv[1]))
expected=json.loads(Path(__file__).with_name('performance.json').read_text())
row=json.loads(CASE.read_text())
for b in BRANCHES:
    events=deepcopy(row[b])
    scenes=expected[b]
    assert chronicle(m,events)==scenes
    words=[]
    for i,s in enumerate(scenes):
        for l in s['lines']: words.extend(re.findall("[a-z]+(?:'[a-z]+)*",l.lower()))
    for i,e in enumerate(events):
        if {e['actor'],e['target']}==VOICE.keys() or (e['kind']=='legacy' and e['year']==76):
            prefix=chronicle(m,events[:i+1])
            assert prefix==scenes[:len(prefix)]
    assert m['banned'].isdisjoint(engine.five(words))
    for e in events:
        if e['kind']=='letter': e.update(truth=not e['truth'],open_at=999)
    assert chronicle(m,events)==scenes
    print(b,'passed')
