from voice import *
from copy import deepcopy

def history_control(rows):
    # Estimate outcome frequency by visible event flags only, no affect.
    counts=defaultdict(Counter)
    errors=defaultdict(list)
    for row in sorted(rows,key=lambda x:x['case']):
        for branch in BRANCHES:
            pairs=defaultdict(list)
            for e in row[branch]:
                if e['kind'] not in ('war','legacy'):
                    pairs[tuple(sorted((e['actor'],e['target'])))].append(visible(e))
            for seq in pairs.values():
                flags=set()
                for i,e in enumerate(seq):
                    k=e['kind']
                    flags.add(k)
                    if k not in ('letter','secret'): continue
                    task='peace' if k=='letter' else 'mercy'
                    key=task,e['truth'],('blood' in flags),('marriage' in flags)
                    y=int(any(f['kind']==task for f in seq[i+1:]))
                    c=counts[key]
                    if row['case']<400: c[y]+=1
                    else: errors[task].append((y-(c[1]+1)/(sum(c.values())+2))**2)
    return {k:sum(v)/len(v) for k,v in errors.items()}

if __name__=='__main__':
    m=prepare(Path(sys.argv[1]))
    expected=json.loads(Path(__file__).with_name('performance.json').read_text())
    row=json.loads(CASE.read_text())
    for b in BRANCHES:
        events=deepcopy(row[b])
        scenes=expected[b]
        assert run(m,events)==scenes
        words=[]
        for i,s in enumerate(scenes):
            assert run(m,events[:s['id']+1])==scenes[:i+1]
            for line in s['lines']+([s['reflection']] if s['reflection'] else []):
                words.extend(line['text'][:-1].lower().split())
        assert m['banned'].isdisjoint(engine.five(words))
        for e in events:
            if e['kind']=='letter': e.update(truth=not e['truth'],open_at=999)
        assert run(m,events)==scenes
        control=run(m,events,False)
        print(b,'guilt without recall',control[-1]['feelings'][next(iter(VOICE))]['guilt'])
    print('event control',history_control(map(json.loads,Path(sys.argv[2]).open())))
