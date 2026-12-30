from test_meeting import *

m=prepare(Path(sys.argv[1]))
for b,r in json.loads((here/'conversation.json').read_text()).items():
    private=packets(fixtures()[b])
    assert r==exchange(m,private)
    # The cloak cannot affect Mera's opening. The undisclosed
    # report must be absent from Corin's evidence after the opening.
    changed=deepcopy(private)
    changed[B]['cloth']='patched' if changed[B]['cloth']=='worn' else 'worn'
    assert exchange(m,changed)['turns'][0]['lines']==r['turns'][0]['lines']
    changed=deepcopy(private)
    changed[A]['record']=not private[A]['record']
    assert exchange(m,changed)['turns'][1]['listener_before']==belief(m['table'],changed[A])
    assert r['turns'][0]['listener_after']==belief(m['table'],dict(private[B],**r['turns'][0]['shared']))
    assert r['final'][A]==belief(m['table'],dict(private[A],**private[B]))
    print(b,'passed')
