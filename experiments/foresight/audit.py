from stage import *
from copy import deepcopy
out=Path(sys.argv[1])
raw=json.load(gzip.open(out/'plans.gz'))
p=Planner(raw['plans'])
m=dict(syntax=raw['syntax'],table=raw['clues'],poet=raw['poet'])
groups=json.loads((ROOT/'witness/performance.json').read_text())
records=json.loads(Path(__file__).with_name('talk.json').read_text())
for b,r in records.items():
    players=old.profiles(groups[b])
    assert perform(m,p,players)==r
    other=deepcopy(players)
    other[A]['private']['location']='hidden' if other[A]['private']['location']=='open' else 'open'
    other[A]['goal']['need']=3.
    assert perform(m,p,other)['plans'][0]==r['plans'][0]
    print(b,'opening action values',r['plans'][0]['continuation'])

def bluff(h,pair):
    if not legal(h): return 0.
    c=pair[len(h)%2]
    return sum(prob*(1 if a.startswith('claim') and not c[0] else bluff(h+(a,),pair))
               for a,prob in p.policy(h,c).items())
if (out/'test.json').exists():
    test=json.loads((out/'test.json').read_text())
    print('mixed bluff probability',sum(n*bluff((),tuple(map(tuple,pair))) for pair,n in test)/sum(n for _,n in test))
