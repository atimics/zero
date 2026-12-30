from test_stakes import *

m=load(Path(sys.argv[1]))
for b,h in json.loads((HERE/'hearing.json').read_text()).items():
    players=h['private']
    assert play(m,players)==h
    alt=play(m,players,True)
    assert all(d['release'] for d in alt['decisions'])
    print(b,'compulsory',alt['result'])
    public={}
    for turn in h['turns']:
        listener=OTHER[turn['speaker']]
        assert belief(m['table'],{**players[listener]['private'],**public})==turn['listener_before']
        public.update(turn['disclosed'])
        assert belief(m['table'],{**players[listener]['private'],**public})==turn['listener_after']
    assert belief(m['table'],public)==h['result']['public_belief']
    changed=deepcopy(players)
    changed[B]['goal']['need']=100
    changed[B]['private']['cloth']=None
    assert play(m,changed)['decisions'][0]==h['decisions'][0]
    if b=='events':
        quiet=deepcopy(m)
        quiet['values']={}
        print('zeroed value model',[(d['item'],d['release']) for d in play(quiet,players)['decisions']])
