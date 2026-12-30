from tell import *

m=prepare(Path(sys.argv[1]))
row=json.loads(CASE.read_text())
expected=json.loads(Path(__file__).with_name('performance.json').read_text())
for b in BRANCHES:
    events=row[b]
    original=packets(m,events)
    for who,p in reversed(list(original.items())):
        assert dict(packet=p,**tell(m,p))==expected[b][who]
    earlier=packets(m,[e for e in events if e['year']<=76])
    assert earlier==original
    changed=deepcopy(events)
    for e in changed:
        if e['kind']=='letter' and e['actor']==WILLEM:
            e.update(belief=not e['belief'],open_at=999)
    assert packets(m,changed)[WILLEM]==original[WILLEM]
    changed=deepcopy(events)
    for e in changed:
        if e['kind']=='legacy' and e['actor']=='Mera Rillbank':
            e['deed']['writer']='Other'
            e['dispute']+=4
    alt=packets(m,changed)
    assert alt['Corin Gannet']==original['Corin Gannet']
    assert alt['Mera Rillbank']['facts']['report'] is None
    assert 'letter' not in alt['Mera Rillbank']['things']
    assert alt[ROSE]==original[ROSE]
    print(b,'passed')
