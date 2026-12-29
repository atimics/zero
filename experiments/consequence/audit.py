from perform_pair import *
from copy import deepcopy

m=prepare(Path(sys.argv[1]))
row=json.loads(CASE.read_text())
perf=json.loads(Path(__file__).with_name('performance.json').read_text())
for b in BRANCHES:
    events=deepcopy(row[b])
    expected=perf[b]
    assert run(m,events)==expected
    words=[]
    for i,s in enumerate(expected):
        assert run(m,events[:s['id']+1])==expected[:i+1]
        for l in s['lines']+([s['image']] if s['image'] else []):
            words.extend(l['text'][:-1].lower().split())
    assert m['banned'].isdisjoint(engine.five(words))
    for e in events:
        if e['kind']=='letter': e.update(truth=not e['truth'],open_at=999)
    assert run(m,events)==expected
    control=run(dict(m,outcomes={'*':m['outcomes']['*']}),events)
    assert all(not s['image'] for s in control[:-1])
    assert control[-1]['image']['delta']==expected[-1]['image']['delta']
    print(b,'passed')
